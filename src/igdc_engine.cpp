
#include "igdc.hpp"
#include "bit_vector.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace igdc {

namespace {

// Bit-level read/write helpers on a 64-bit word array (LSB-first per word)
inline uint64_t get_bit(const std::vector<uint64_t>& words, uint64_t idx) {
    return (words[idx >> 6] >> (idx & 63ULL)) & 1ULL;
}

inline void set_bit(std::vector<uint64_t>& words, uint64_t idx, uint64_t val) {
    const uint64_t w = idx >> 6;
    const uint64_t b = idx & 63ULL;
    words[w] = (words[w] & ~(1ULL << b)) | ((val & 1ULL) << b);
}

// Swap two adjacent blocks of size 2^k starting at block_idx * 2^k and (block_idx + 1) * 2^k
void swap_adjacent_blocks(std::vector<uint64_t>& words, uint32_t k, uint32_t block_idx) {
    const uint64_t block_bits = 1ULL << k;
    const uint64_t start_a = static_cast<uint64_t>(block_idx) * block_bits;
    const uint64_t start_b = start_a + block_bits;

    // Fast path when blocks align to 64-bit word boundaries (k >= 6)
    if (k >= 6) {
        const size_t word_count = static_cast<size_t>(block_bits >> 6);
        const size_t word_a = static_cast<size_t>(start_a >> 6);
        const size_t word_b = static_cast<size_t>(start_b >> 6);
        for (size_t i = 0; i < word_count; ++i) {
            std::swap(words[word_a + i], words[word_b + i]);
        }
        return;
    }

    // Bit-level swap for sub-word blocks (k < 6)
    for (uint64_t offset = 0; offset < block_bits; ++offset) {
        const uint64_t bit_a = get_bit(words, start_a + offset);
        const uint64_t bit_b = get_bit(words, start_b + offset);
        if (bit_a != bit_b) {
            set_bit(words, start_a + offset, bit_b);
            set_bit(words, start_b + offset, bit_a);
        }
    }
}

// Compute net improvement in alignment with target [0...0 (zero_count) | 1...1]
// Positive delta means swapping adjacent blocks (block_idx, block_idx + 1) moves closer to target.
int64_t evaluate_swap_gain(const std::vector<uint64_t>& words,
                            uint32_t k,
                            uint32_t block_idx,
                            uint64_t zero_count) {
    const uint64_t block_bits = 1ULL << k;
    const uint64_t start_a = static_cast<uint64_t>(block_idx) * block_bits;
    const uint64_t start_b = start_a + block_bits;

    int64_t gain = 0;
    for (uint64_t offset = 0; offset < block_bits; ++offset) {
        const uint64_t pos_a = start_a + offset;
        const uint64_t pos_b = start_b + offset;
        const uint64_t bit_a = get_bit(words, pos_a);
        const uint64_t bit_b = get_bit(words, pos_b);

        if (bit_a == bit_b) continue;

        const uint64_t target_a = (pos_a < zero_count) ? 0ULL : 1ULL;
        const uint64_t target_b = (pos_b < zero_count) ? 0ULL : 1ULL;

        const int64_t before = (bit_a == target_a ? 1 : 0) + (bit_b == target_b ? 1 : 0);
        const int64_t after  = (bit_b == target_a ? 1 : 0) + (bit_a == target_b ? 1 : 0);
        gain += (after - before);
    }
    return gain;
}

// Compact bitstream writer/reader for variable-width (N - k) swap indices
struct BitWriter {
    std::vector<uint8_t> bytes;
    uint64_t bit_pos = 0;

    void write(uint32_t value, uint32_t num_bits) {
        for (uint32_t i = 0; i < num_bits; ++i) {
            const size_t byte_idx = static_cast<size_t>(bit_pos >> 3);
            if (byte_idx >= bytes.size()) {
                bytes.push_back(0);
            }
            if ((value >> i) & 1U) {
                bytes[byte_idx] |= static_cast<uint8_t>(1U << (bit_pos & 7ULL));
            }
            ++bit_pos;
        }
    }
};

struct BitReader {
    std::span<const uint8_t> bytes;
    uint64_t bit_pos = 0;

    uint32_t read(uint32_t num_bits) {
        uint32_t value = 0;
        for (uint32_t i = 0; i < num_bits; ++i) {
            const size_t byte_idx = static_cast<size_t>(bit_pos >> 3);
            if (byte_idx >= bytes.size()) {
                throw std::runtime_error("IGDC archive truncated while reading swap indices");
            }
            if ((bytes[byte_idx] >> (bit_pos & 7ULL)) & 1U) {
                value |= (1U << i);
            }
            ++bit_pos;
        }
        return value;
    }
};

} // namespace

std::vector<uint8_t> compress(std::span<const uint8_t> input, StreamType type) {
    ArchiveHeader header{};
    header.type = type;
    header.original_size = input.size();

    if (input.empty()) {
        header.compressed_size = sizeof(ArchiveHeader);
        std::vector<uint8_t> out(sizeof(ArchiveHeader));
        std::memcpy(out.data(), &header, sizeof(ArchiveHeader));
        return out;
    }

    // Stage 1 & 2: Count 0s/1s and pad with 1s to next power of 2 (L = 2^N)
    PreparedBitVector pbv = prepare_bit_vector(input);
    const uint64_t L = pbv.stats.padded_bit_length;
    const uint32_t N = static_cast<uint32_t>(std::countr_zero(L));
    const uint64_t zero_count = pbv.stats.zero_count;

    // Stage 3: Hierarchical power-of-2 adjacent block swaps (k = N-1 down to 0)
    // counts[level] stores how many swaps occurred at bit level k = (N - 1 - level)
    std::vector<uint32_t> counts(N, 0);
    std::vector<std::vector<uint32_t>> level_swaps(N);

    for (int32_t k = static_cast<int32_t>(N) - 1; k >= 0; --k) {
        const uint32_t uk = static_cast<uint32_t>(k);
        const uint32_t level_idx = (N - 1U) - uk;
        const uint32_t index_bits = N - uk; // 1 bit at k=N-1, 2 bits at k=N-2, ...
        const uint64_t num_blocks = 1ULL << index_bits;

        bool progress = true;
        while (progress) {
            progress = false;

            // Find best profitable adjacent swap at current level k
            int64_t best_gain_k = 0;
            uint32_t best_idx_k = 0;
            for (uint64_t i = 0; i + 1 < num_blocks; ++i) {
                const int64_t g = evaluate_swap_gain(pbv.words, uk, static_cast<uint32_t>(i), zero_count);
                if (g > best_gain_k) {
                    best_gain_k = g;
                    best_idx_k = static_cast<uint32_t>(i);
                }
            }

            if (best_gain_k <= 0) {
                break; // No improving swap at level k; drop to k - 1
            }

            // Lookahead one level down (k - 1) to check if dropping down is strictly more profitable
            if (k > 0) {
                const uint32_t lower_k = uk - 1U;
                const uint32_t lower_index_bits = N - lower_k;
                const uint64_t lower_blocks = 1ULL << lower_index_bits;

                int64_t best_gain_lower = 0;
                for (uint64_t j = 0; j + 1 < lower_blocks; ++j) {
                    const int64_t g_low = evaluate_swap_gain(pbv.words, lower_k, static_cast<uint32_t>(j), zero_count);
                    if (g_low > best_gain_lower) {
                        best_gain_lower = g_low;
                    }
                }

                // Compare gain per index-bit spent: (best_gain_lower / lower_index_bits) > (best_gain_k / index_bits)
                if (best_gain_lower * static_cast<int64_t>(index_bits) >
                    best_gain_k * static_cast<int64_t>(lower_index_bits)) {
                    break; // More profitable to drop down to level k - 1 now
                }
            }

            // Execute swap and record index
            swap_adjacent_blocks(pbv.words, uk, best_idx_k);
            level_swaps[level_idx].push_back(best_idx_k);
            counts[level_idx]++;
            progress = true;
        }
    }

    // Serialize payload:
    // [uint8_t N] [uint64_t zero_count] [uint32_t counts[0..N-1]] [bit-packed swap indices] [residual bits if not fully sorted]
    BitWriter writer;
    for (uint32_t level_idx = 0; level_idx < N; ++level_idx) {
        const uint32_t uk = (N - 1U) - level_idx;
        const uint32_t index_bits = N - uk;
        for (uint32_t swap_idx : level_swaps[level_idx]) {
            writer.write(swap_idx, index_bits);
        }
    }

    // Check if vector reached exact canonical state [0...0 | 1...1]; if any residual bits remain, store residual
    bool exact_canonical = true;
    for (uint64_t pos = 0; pos < L; ++pos) {
        const uint64_t expected = (pos < zero_count) ? 0ULL : 1ULL;
        if (get_bit(pbv.words, pos) != expected) {
            exact_canonical = false;
            break;
        }
    }

    const uint8_t has_residual = exact_canonical ? 0 : 1;
    const size_t residual_bytes = exact_canonical ? 0 : static_cast<size_t>(input.size());

    const size_t metadata_size = sizeof(ArchiveHeader)
                               + sizeof(uint8_t)                  // N
                               + sizeof(uint64_t)                 // zero_count
                               + sizeof(uint8_t)                  // has_residual
                               + (N * sizeof(uint32_t));          // counts array

    const size_t total_size = metadata_size + writer.bytes.size() + residual_bytes;
    header.compressed_size = total_size;

    std::vector<uint8_t> archive(total_size);
    size_t cursor = 0;

    std::memcpy(archive.data() + cursor, &header, sizeof(ArchiveHeader));
    cursor += sizeof(ArchiveHeader);

    const uint8_t n_byte = static_cast<uint8_t>(N);
    std::memcpy(archive.data() + cursor, &n_byte, sizeof(uint8_t));
    cursor += sizeof(uint8_t);

    std::memcpy(archive.data() + cursor, &zero_count, sizeof(uint64_t));
    cursor += sizeof(uint64_t);

    std::memcpy(archive.data() + cursor, &has_residual, sizeof(uint8_t));
    cursor += sizeof(uint8_t);

    std::memcpy(archive.data() + cursor, counts.data(), N * sizeof(uint32_t));
    cursor += N * sizeof(uint32_t);

    if (!writer.bytes.empty()) {
        std::memcpy(archive.data() + cursor, writer.bytes.data(), writer.bytes.size());
        cursor += writer.bytes.size();
    }

    if (has_residual) {
