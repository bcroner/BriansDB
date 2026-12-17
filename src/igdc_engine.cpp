#include "igdc.hpp"
#include "bit_vector.hpp"
#include "bit_ops.hpp"
#include "transforms.hpp"
#include "swap_codec.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace igdc {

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

    std::vector<uint8_t> transformed = apply_forward_transform(input, type);

    PreparedBitVector pbv = prepare_bit_vector(transformed);
    const uint64_t L = pbv.stats.padded_bit_length;
    const uint32_t N = static_cast<uint32_t>(std::countr_zero(L));
    const uint64_t zero_count = pbv.stats.zero_count;

    PrefixPopcount pop_table;
    pop_table.build(pbv.words);

    std::vector<uint32_t> counts(N, 0);
    std::vector<std::vector<uint32_t>> level_swaps(N);

    for (int32_t k = static_cast<int32_t>(N) - 1; k >= 1; --k) {
        const uint32_t uk = static_cast<uint32_t>(k);
        const uint32_t level_idx = (N - 1U) - uk;
        const uint32_t index_bits = N - uk;
        const uint64_t num_blocks = 1ULL << index_bits;

        bool progress = true;
        while (progress) {
            progress = false;

            const auto [first_one, last_zero] = find_active_bounds(pbv.words, L);
            if (first_one >= last_zero || first_one >= zero_count) {
                break;
            }

            const uint64_t start_block = (first_one >> uk);
            const uint64_t end_block = std::min(num_blocks - 1ULL, (last_zero >> uk) + 1ULL);

            int64_t best_gain_k = 0;
            uint32_t best_idx_k = 0;
            for (uint64_t i = start_block; i < end_block; ++i) {
                const int64_t g = evaluate_swap_gain_fast(
                    pbv.words, pop_table, uk, static_cast<uint32_t>(i), zero_count);
                if (g > best_gain_k) {
                    best_gain_k = g;
                    best_idx_k = static_cast<uint32_t>(i);
                }
            }

            if (best_gain_k <= 0) {
                break;
            }

            const uint32_t lower_k = uk - 1U;
            const uint32_t lower_index_bits = N - lower_k;
            const uint64_t lower_blocks = 1ULL << lower_index_bits;
            const uint64_t low_start = (first_one >> lower_k);
            const uint64_t low_end = std::min(lower_blocks - 1ULL, (last_zero >> lower_k) + 1ULL);

            int64_t best_gain_lower = 0;
            for (uint64_t j = low_start; j < low_end; ++j) {
                const int64_t g_low = evaluate_swap_gain_fast(
                    pbv.words, pop_table, lower_k, static_cast<uint32_t>(j), zero_count);
                if (g_low > best_gain_lower) {
                    best_gain_lower = g_low;
                }
            }

            if (best_gain_lower * static_cast<int64_t>(index_bits) >
                best_gain_k * static_cast<int64_t>(lower_index_bits)) {
                break;
            }

            swap_adjacent_blocks(pbv.words, &pop_table, uk, best_idx_k);
            level_swaps[level_idx].push_back(best_idx_k);
            counts[level_idx]++;
            progress = true;
        }
    }

    {
        const uint32_t level_idx = N - 1U;
        uint64_t next_zero_slot = 0;
        while (next_zero_slot < zero_count && get_bit(pbv.words, next_zero_slot) == 0ULL) {
            ++next_zero_slot;
        }

        for (uint64_t pos = zero_count; pos < L && next_zero_slot < zero_count; ++pos) {
            if (get_bit(pbv.words, pos) == 0ULL) {
                for (uint64_t cur = pos; cur > next_zero_slot; --cur) {
                    const uint32_t swap_idx = static_cast<uint32_t>(cur - 1ULL);
                    level_swaps[level_idx].push_back(swap_idx);
                    counts[level_idx]++;
                }
                set_bit(pbv.words, next_zero_slot, 0ULL);
                set_bit(pbv.words, pos, 1ULL);
                while (next_zero_slot < zero_count && get_bit(pbv.words, next_zero_slot) == 0ULL) {
                    ++next_zero_slot;
                }
            }
        }
    }

    BitWriter raw_writer;
    for (uint32_t level_idx = 0; level_idx < N; ++level_idx) {
        const uint32_t uk = (N - 1U) - level_idx;
        const uint32_t index_bits = N - uk;
        for (uint32_t swap_idx : level_swaps[level_idx]) {
            raw_writer.write(swap_idx, index_bits);
        }
    }

    std::vector<uint8_t> entropy_bytes = encode_swaps_entropy(level_swaps);
    const bool use_entropy = (entropy_bytes.size() < raw_writer.bytes.size());
    const std::vector<uint8_t>& swap_payload = use_entropy ? entropy_bytes : raw_writer.bytes;

    const uint8_t flags = static_cast<uint8_t>(use_entropy ? 2U : 0U);
    const uint32_t swap_payload_size = static_cast<uint32_t>(swap_payload.size());

    const size_t metadata_size = sizeof(ArchiveHeader) + sizeof(uint8_t) + sizeof(uint64_t)
                               + sizeof(uint8_t) + sizeof(uint32_t) + (N * sizeof(uint32_t));
    const size_t total_size = metadata_size + swap_payload.size();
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

    std::memcpy(archive.data() + cursor, &flags, sizeof(uint8_t));
    cursor += sizeof(uint8_t);

    std::memcpy(archive.data() + cursor, &swap_payload_size, sizeof(uint32_t));
    cursor += sizeof(uint32_t);

    std::memcpy(archive.data() + cursor, counts.data(), N * sizeof(uint32_t));
    cursor += N * sizeof(uint32_t);

    if (!swap_payload.empty()) {
        std::memcpy(archive.data() + cursor, swap_payload.data(), swap_payload.size());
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

    const uint8_t flags = archive[cursor++];
    const bool use_entropy = (flags & 2U) != 0;

    uint32_t swap_payload_size = 0;
    std::memcpy(&swap_payload_size, archive.data() + cursor, sizeof(uint32_t));
    cursor += sizeof(uint32_t);

    std::vector<uint32_t> counts(N);
    std::memcpy(counts.data(), archive.data() + cursor, N * sizeof(uint32_t));
    cursor += N * sizeof(uint32_t);

    const uint64_t L = 1ULL << N;
    const size_t num_words = static_cast<size_t>((L + 63ULL) / 64ULL);
    std::vector<uint64_t> words(num_words, ~0ULL);

    std::vector<std::vector<uint32_t>> level_swaps(N);
    if (use_entropy) {
        level_swaps = decode_swaps_entropy(archive.subspan(cursor, swap_payload_size), counts);
    } else {
        BitReader reader{archive.subspan(cursor, swap_payload_size), 0};
        for (uint32_t level_idx = 0; level_idx < N; ++level_idx) {
            const uint32_t uk = (N - 1U) - level_idx;
            const uint32_t index_bits = N - uk;
            level_swaps[level_idx].resize(counts[level_idx]);
            for (uint32_t s = 0; s < counts[level_idx]; ++s) {
                level_swaps[level_idx][s] = reader.read(index_bits);
            }
        }
    }

    for (uint64_t pos = 0; pos < zero_count; ++pos) {
        set_bit(words, pos, 0ULL);
    }

    for (int32_t level_idx = static_cast<int32_t>(N) - 1; level_idx >= 0; --level_idx) {
        const uint32_t uk = (N - 1U) - static_cast<uint32_t>(level_idx);
        const auto& swaps = level_swaps[static_cast<size_t>(level_idx)];
        for (auto it = swaps.rbegin(); it != swaps.rend(); ++it) {
            swap_adjacent_blocks(words, nullptr, uk, *it);
        }
    }

    std::vector<uint8_t> transformed(static_cast<size_t>(header.original_size));
    for (size_t i = 0; i < transformed.size(); ++i) {
        const size_t word_idx = i / 8;
        const size_t bit_shift = (i % 8) * 8;
        transformed[i] = static_cast<uint8_t>((words[word_idx] >> bit_shift) & 0xFFULL);
    }

    return apply_inverse_transform(transformed, header.type);
}

} // namespace igdc
