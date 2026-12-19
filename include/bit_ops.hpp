#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <utility>
#include <vector>

namespace igdc {

inline uint64_t get_bit(const std::vector<uint64_t>& words, uint64_t idx) {
    return (words[idx >> 6] >> (idx & 63ULL)) & 1ULL;
}

inline void set_bit(std::vector<uint64_t>& words, uint64_t idx, uint64_t val) {
    const uint64_t w = idx >> 6;
    const uint64_t b = idx & 63ULL;
    words[w] = (words[w] & ~(1ULL << b)) | ((val & 1ULL) << b);
}

inline std::pair<uint64_t, uint64_t> find_active_bounds(const std::vector<uint64_t>& words, uint64_t total_bits) {
    uint64_t first_one = total_bits;
    for (size_t w = 0; w < words.size(); ++w) {
        if (words[w] != 0ULL) {
            first_one = (static_cast<uint64_t>(w) << 6) + static_cast<uint64_t>(std::countr_zero(words[w]));
            break;
        }
    }

    uint64_t last_zero = 0;
    for (size_t w = words.size(); w > 0; --w) {
        const uint64_t inv = ~words[w - 1];
        if (inv != 0ULL) {
            const uint64_t highest_zero_in_word = 63ULL - static_cast<uint64_t>(std::countl_zero(inv));
            last_zero = (static_cast<uint64_t>(w - 1) << 6) + highest_zero_in_word;
            break;
        }
    }

    return {first_one, last_zero};
}

struct PrefixPopcount {
    std::vector<uint64_t> prefix;

    void build(const std::vector<uint64_t>& words) {
        prefix.resize(words.size() + 1);
        prefix[0] = 0;
        for (size_t i = 0; i < words.size(); ++i) {
            prefix[i + 1] = prefix[i] + static_cast<uint64_t>(std::popcount(words[i]));
        }
    }

    void update_range(const std::vector<uint64_t>& words, size_t word_start, size_t word_end) {
        for (size_t i = word_start; i < word_end; ++i) {
            prefix[i + 1] = prefix[i] + static_cast<uint64_t>(std::popcount(words[i]));
        }
    }

    inline uint64_t count_ones_before(const std::vector<uint64_t>& words, uint64_t bit_pos) const {
        const size_t w = static_cast<size_t>(bit_pos >> 6);
        const uint64_t rem = bit_pos & 63ULL;
        uint64_t total = prefix[w];
        if (rem > 0 && w < words.size()) {
            const uint64_t mask = (1ULL << rem) - 1ULL;
            total += static_cast<uint64_t>(std::popcount(words[w] & mask));
        }
        return total;
    }

    inline uint64_t count_ones_range(const std::vector<uint64_t>& words,
                                     uint64_t start_bit,
                                     uint64_t end_bit) const {
        if (end_bit <= start_bit) return 0;
        return count_ones_before(words, end_bit) - count_ones_before(words, start_bit);
    }
};

inline void swap_adjacent_blocks(std::vector<uint64_t>& words,
                                 PrefixPopcount* pop_table,
                                 uint32_t k,
                                 uint32_t block_idx) {
    const uint64_t block_bits = 1ULL << k;
    const uint64_t start_a = static_cast<uint64_t>(block_idx) * block_bits;
    const uint64_t start_b = start_a + block_bits;
    const uint64_t end_b   = start_b + block_bits;

    if (k >= 6) {
        const size_t word_count = static_cast<size_t>(block_bits >> 6);
        const size_t word_a = static_cast<size_t>(start_a >> 6);
        const size_t word_b = static_cast<size_t>(start_b >> 6);
        for (size_t i = 0; i < word_count; ++i) {
            std::swap(words[word_a + i], words[word_b + i]);
        }
        if (pop_table) {
            pop_table->update_range(words, word_a, static_cast<size_t>(end_b >> 6));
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
    if (pop_table) {
        const size_t w_start = static_cast<size_t>(start_a >> 6);
        const size_t w_end   = static_cast<size_t>((end_b + 63ULL) >> 6);
        pop_table->update_range(words, w_start, w_end);
    }
}

inline int64_t evaluate_swap_gain_fast(const std::vector<uint64_t>& words,
                                       const PrefixPopcount& pop_table,
                                       uint32_t k,
                                       uint32_t block_idx,
                                       uint64_t zero_count) {
    const uint64_t block_bits = 1ULL << k;
    const uint64_t start_a = static_cast<uint64_t>(block_idx) * block_bits;
    const uint64_t start_b = start_a + block_bits;
    const uint64_t end_b   = start_b + block_bits;

    // A swap only changes anything if the pair [start_a, end_b) straddles the
    // zero/one boundary at zero_count.
    if (end_b <= zero_count || start_a >= zero_count) {
        return 0;
    }

    // Exact gain: the drop in the number of 1-bits inside the zero zone
    // [0, zero_count) caused by swapping block A with block B. This count is the
    // number of misplaced bit pairs, a non-negative integer, so a loop that
    // only accepts swaps with gain > 0 always terminates.
    const uint64_t before = pop_table.count_ones_range(words, start_a, zero_count);

    // After the swap, positions [start_a, start_b) hold the old bits of B.
    // Old bit q (in B) lands at q - block_bits, which is in the zero zone when
    // q < zero_count + block_bits.
    const uint64_t b_moved_end = std::min(end_b, zero_count + block_bits);
    const uint64_t after_from_b = pop_table.count_ones_range(words, start_b, b_moved_end);

    // Positions [start_b, end_b) hold the old bits of A. Old bit q (in A) lands
    // at q + block_bits, which is in the zero zone when q < zero_count - block_bits.
    uint64_t after_from_a = 0;
    if (zero_count > block_bits) {
        const uint64_t a_moved_end = std::min(start_b, zero_count - block_bits);
        after_from_a = pop_table.count_ones_range(words, start_a, a_moved_end);
    }

    return static_cast<int64_t>(before) -
           static_cast<int64_t>(after_from_b + after_from_a);
}

} // namespace igdc
