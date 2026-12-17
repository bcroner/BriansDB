#pragma once

#include <bit>
#include <cstdint>
#include <span>
#include <vector>

namespace igdc {

struct BitStats {
    uint64_t original_bit_length = 0;
    uint64_t padded_bit_length   = 0;
    uint64_t zero_count          = 0;
    uint64_t one_count           = 0; // Original count of 1s before padding
    uint64_t padded_ones_added   = 0;
};

struct PreparedBitVector {
    std::vector<uint64_t> words; // 64-bit packed representation, power-of-2 bit length
    BitStats stats;
};

inline PreparedBitVector prepare_bit_vector(std::span<const uint8_t> input) {
    PreparedBitVector result;
    const uint64_t orig_bits = input.size() * 8ULL;
    result.stats.original_bit_length = orig_bits;

    if (orig_bits == 0) {
        return result;
    }

    // 1. Count 0s and 1s across the input bit vector
    uint64_t ones = 0;
    for (uint8_t byte : input) {
        ones += static_cast<uint64_t>(std::popcount(byte));
    }
    result.stats.one_count  = ones;
    result.stats.zero_count = orig_bits - ones;

    // 2. Pad with 1s up to the next perfect power of 2
    const uint64_t target_bits = std::bit_ceil(orig_bits);
    const uint64_t pad_bits    = target_bits - orig_bits;

    result.stats.padded_bit_length = target_bits;
    result.stats.padded_ones_added = pad_bits;

    const size_t num_words = static_cast<size_t>((target_bits + 63ULL) / 64ULL);
    result.words.resize(num_words, ~0ULL); // Pre-fill all bits with 1s

    // Copy original bytes into 64-bit words (preserving trailing 1-padding)
    for (size_t i = 0; i < input.size(); ++i) {
        const size_t word_idx = i / 8;
        const size_t bit_shift = (i % 8) * 8;
        const uint64_t mask = ~(0xFFULL << bit_shift);
        result.words[word_idx] = (result.words[word_idx] & mask) |
                                 (static_cast<uint64_t>(input[i]) << bit_shift);
    }

    return result;
}

} // namespace igdc
