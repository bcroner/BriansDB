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

inline uint64_t get_bit(const std::vector<uint64_t>& words, uint64_t idx) {
    return (words[idx >> 6] >> (idx & 63ULL)) & 1ULL;
}

inline void set_bit(std::vector<uint64_t>& words, uint64_t idx, uint64_t val) {
    const uint64_t w = idx >> 6;
    const uint64_t b = idx & 63ULL;
    words[w] = (words[w] & ~(1ULL << b)) | ((val & 1ULL) << b);
}

void swap_adjacent_blocks(std::vector<uint64_t>& words, uint32_t k, uint32_t block_idx) {
    const uint64_t block_bits = 1ULL << k;
    const uint64_t start_a = static_cast<uint64_t>(block_idx) * block_bits;
    const uint64_t start_b = start_a + block_bits;

    if (k >= 6) {
        const size_t word_count = static_cast<size_t>(block_bits >> 6);
        const size_t word_a = static_cast<size_t>(start_a >> 6);
        const size_t word_b = static_cast<size_t>(start_b >> 6);
        for (size_t i = 0; i < word_count; ++i) {
            std::swap(words[word_a + i], words[word_b + i]);
        }
        return;
    }

    for (uint64_t offset = 0; offset < block_bits; ++offset) {
        const uint64_t bit_a = get_bit(words, start_a + offset);
        const uint64_t bit_b = get_bit(words, start_b + offset);
        if (bit_a != bit_b) {
            set_bit(words, start_a + offset, bit_b);
            set_bit(words, start_b + offset, bit_a);
        }
    }
}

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

    PreparedBitVector pbv = prepare_bit_vector(input);
    const uint64_t L = pbv.stats.padded_bit_length;
    const uint32_t N = static_cast<uint32_t>(std::countr_zero(L));
    const uint64_t zero_count = pbv.stats.zero_count;

    std::vector<uint32_t> counts(N, 0);
    std::vector<std::vector<uint32_t>> level_swaps(N);

    for (int32_t k = static_cast<int32_t>(N) - 1; k >= 0; --k) {
        const uint32_t uk = static_cast<uint32_t>(k);
        const uint32_t level_idx = (N - 1U) - uk;
        const uint32_t index_bits = N - uk;
        const uint64_t num_blocks = 1ULL << index_bits;

        bool progress = true;
        while (progress) {
            progress = false;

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
                break;
            }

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

                if (best_gain_lower * static_cast<int64_t>(index_bits) >
                    best_gain_k * static_cast<int64_t>(lower_index_bits)) {
                    break;
                }
            }

            swap_adjacent_blocks(pbv.words, uk, best_idx_k);
            level_swaps[level_idx].push_back(best_idx_k);
            counts[level_idx]++;
            progress = true;
        }
    }

    BitWriter writer;
    for (uint32_t level_idx = 0; level_idx < N; ++level_idx) {
        const uint32_t uk = (N - 1U) - level_idx;
        const uint32_t index_bits = N - uk;
        for (uint32_t swap_idx : level_swaps[level_idx]) {
            writer.write(swap_idx, index_bits);
        }
    }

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
                               + sizeof(uint8_t)
                               + sizeof(uint64_t)
                               + sizeof(uint8_t)
                               + (N * sizeof(uint32_t));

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
        for (size_t i = 0; i < residual_bytes; ++i) {
            const size_t word_idx = i / 8;
            const size_t bit_shift = (i % 8) * 8;
            archive[cursor + i] = static_cast<uint8_t>((pbv.words[word_idx] >> bit_shift) & 0xFFULL);
        }
    }

    return archive;
}

std::vector<uint8_t> decompress(std::span<const uint8_t> archive) {
    if (archive.size() < sizeof(ArchiveHeader)) {
        throw std::runtime_error("Invalid IGDC archive: header too small");
    }

    ArchiveHeader header{};
    std::memcpy(&header, archive.data(), sizeof(ArchiveHeader));
    if (std::memcmp(header.magic, "IGDC", 4) != 0) {
        throw std::runtime_error("Invalid IGDC archive: bad magic bytes");
    }

    if (header.original_size == 0) {
        return {};
    }

    size_t cursor = sizeof(ArchiveHeader);
    const uint8_t N = archive[cursor++];

    uint64_t zero_count = 0;
    std::memcpy(&zero_count, archive.data() + cursor, sizeof(uint64_t));
    cursor += sizeof(uint64_t);

    const uint8_t has_residual = archive[cursor++];

    std::vector<uint32_t> counts(N);
    std::memcpy(counts.data(), archive.data() + cursor, N * sizeof(uint32_t));
    cursor += N * sizeof(uint32_t);

    const uint64_t L = 1ULL << N;
    const size_t num_words = static_cast<size_t>((L + 63ULL) / 64ULL);
    std::vector<uint64_t> words(num_words, ~0ULL);

    uint64_t total_index_bits = 0;
    for (uint32_t level_idx = 0; level_idx < N; ++level_idx) {
        const uint32_t uk = (N - 1U) - level_idx;
        const uint32_t index_bits = N - uk;
        total_index_bits += static_cast<uint64_t>(counts[level_idx]) * index_bits;
    }

    const size_t packed_index_bytes = static_cast<size_t>((total_index_bits + 7ULL) / 8ULL);
    BitReader reader{archive.subspan(cursor, packed_index_bytes), 0};
    std::vector<std::vector<uint32_t>> level_swaps(N);
    for (uint32_t level_idx = 0; level_idx < N; ++level_idx) {
        const uint32_t uk = (N - 1U) - level_idx;
        const uint32_t index_bits = N - uk;
        level_swaps[level_idx].resize(counts[level_idx]);
        for (uint32_t s = 0; s < counts[level_idx]; ++s) {
            level_swaps[level_idx][s] = reader.read(index_bits);
        }
    }
    cursor += packed_index_bytes;
    if (has_residual) {
        const size_t orig_bytes = static_cast<size_t>(header.original_size);
        for (size_t i = 0; i < orig_bytes; ++i) {
            const size_t word_idx = i / 8;
            const size_t bit_shift = (i % 8) * 8;
            const uint64_t mask = ~(0xFFULL << bit_shift);
            words[word_idx] = (words[word_idx] & mask) |
            (static_cast<uint64_t>(archive[cursor + i]) << bit_shift);
        }
    } else {
        for (uint64_t pos = 0; pos < zero_count; ++pos) {
            set_bit(words, pos, 0ULL);
        }
    }
    for (int32_t level_idx = static_cast<int32_t>(N) - 1; level_idx >= 0; --level_idx) {
        const uint32_t uk = (N - 1U) - static_cast<uint32_t>(level_idx);
        const auto& swaps = level_swaps[static_cast<size_t>(level_idx)];
        for (auto it = swaps.rbegin(); it != swaps.rend(); ++it) {
            swap_adjacent_blocks(words, uk, *it);
        }
    }
    std::vector<uint8_t> restored(static_cast<size_t>(header.original_size));
    for (size_t i = 0; i < restored.size(); ++i) {
        const size_t word_idx = i / 8;
        const size_t bit_shift = (i % 8) * 8;
        restored[i] = static_cast<uint8_t>((words[word_idx] >> bit_shift) & 0xFFULL);
    }
return restored;
}
} // namespace igdc
