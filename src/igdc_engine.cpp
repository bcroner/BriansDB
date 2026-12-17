#include "igdc.hpp"
#include "bit_vector.hpp"
#include "transforms.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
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

std::pair<uint64_t, uint64_t> find_active_bounds(const std::vector<uint64_t>& words, uint64_t total_bits) {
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

void swap_adjacent_blocks(std::vector<uint64_t>& words,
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

    if (end_b <= zero_count || start_a >= zero_count) {
        return 0;
    }

    const uint64_t a_zero_end = std::min(start_b, zero_count);
    const uint64_t ones_a_in_zero_zone = pop_table.count_ones_range(words, start_a, a_zero_end);

    uint64_t ones_b_in_zero_zone = 0;
    if (start_b < zero_count) {
        const uint64_t b_zero_end = std::min(end_b, zero_count);
        ones_b_in_zero_zone = pop_table.count_ones_range(words, start_b, b_zero_end);
    }

    const uint64_t b_one_start = std::max(start_b, zero_count);
    const uint64_t ones_b_in_one_zone = (end_b > b_one_start)
        ? pop_table.count_ones_range(words, b_one_start, end_b)
        : 0ULL;

    const uint64_t a_one_start = std::max(start_a, zero_count);
    const uint64_t ones_a_in_one_zone = (start_b > a_one_start)
        ? pop_table.count_ones_range(words, a_one_start, start_b)
        : 0ULL;

    const int64_t delta_zero_zone = static_cast<int64_t>(ones_a_in_zero_zone)
                                  - static_cast<int64_t>(ones_b_in_zero_zone);
    const int64_t delta_one_zone  = static_cast<int64_t>(ones_b_in_one_zone)
                                  - static_cast<int64_t>(ones_a_in_one_zone);

    return delta_zero_zone + delta_one_zone;
}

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

    // Elias-Gamma prefix-free variable-length code for positive integers (>= 1)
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

// Entropy-encode level swap indices using Signed ZigZag Delta + RLE + Elias-Gamma
std::vector<uint8_t> encode_swaps_entropy(const std::vector<std::vector<uint32_t>>& level_swaps) {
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

std::vector<std::vector<uint32_t>> decode_swaps_entropy(std::span<const uint8_t> stream,
                                                        const std::vector<uint32_t>& counts) {
    BitReader reader{stream, 0};
    std::vector<std::vector<uint32_t>> level_swaps(counts.size());

    for (size_t level_idx = 0; level_idx < counts.size(); ++level_idx) {
        const uint32_t target_count = counts[level_idx];
        if (target_count == 0) continue;

        level_swaps[level_idx].reserve(target_count);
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
} // namespace
std::vector<uint8_t> compress(std::span input, StreamType type) {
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
for (int32_t k = static_cast<int32_t>(N) - 1; k >= 0; --k) {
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
if (k > 0) {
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
}
swap_adjacent_blocks(pbv.words, &pop_table, uk, best_idx_k);
level_swaps[level_idx].push_back(best_idx_k);
counts[level_idx]++;
progress = true;
}
}
// Build fixed-width packed stream
BitWriter raw_writer;
for (uint32_t level_idx = 0; level_idx < N; ++level_idx) {
const uint32_t uk = (N - 1U) - level_idx;
const uint32_t index_bits = N - uk;
for (uint32_t swap_idx : level_swaps[level_idx]) {
raw_writer.write(swap_idx, index_bits);
}
}
// Build RLE + Delta + Elias-Gamma entropy stream and pick the smaller representation
std::vector<uint8_t> entropy_bytes = encode_swaps_entropy(level_swaps);
const bool use_entropy = (entropy_bytes.size() < raw_writer.bytes.size());
const std::vector<uint8_t>& swap_payload = use_entropy ? entropy_bytes : raw_writer.bytes;
bool exact_canonical = true;
for (uint64_t pos = 0; pos < L; ++pos) {
const uint64_t expected = (pos < zero_count) ? 0ULL : 1ULL;
if (get_bit(pbv.words, pos) != expected) {
exact_canonical = false;
break;
}
}
// Flags byte: bit 0 = has_residual, bit 1 = use_entropy
const uint8_t flags = static_cast<uint8_t>((exact_canonical ? 0U : 1U) | (use_entropy ? 2U : 0U));
const size_t residual_bytes = exact_canonical ? 0 : transformed.size();
const uint32_t swap_payload_size = static_cast<uint32_t>(swap_payload.size());
const size_t metadata_size = sizeof(ArchiveHeader)
+ sizeof(uint8_t)          // N
+ sizeof(uint64_t)         // zero_count
+ sizeof(uint8_t)          // flags
+ sizeof(uint32_t)         // swap_payload_size
+ (N * sizeof(uint32_t));  // counts
const size_t total_size = metadata_size + swap_payload.size() + residual_bytes;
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
cursor += swap_payload.size();
}
if (!exact_canonical) {
for (size_t i = 0; i < residual_bytes; ++i) {
const size_t word_idx = i / 8;
const size_t bit_shift = (i % 8) * 8;
archive[cursor + i] = static_cast<uint8_t>((pbv.words[word_idx] >> bit_shift) & 0xFFULL);
}
}
return archive;
}
std::vector<uint8_t> decompress(std::span archive) {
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
const bool has_residual = (flags & 1U) != 0;
const bool use_entropy  = (flags & 2U) != 0;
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
cursor += swap_payload_size;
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
std::vector<uint8_t> transformed(static_cast<size_t>(header.original_size));
for (size_t i = 0; i < transformed.size(); ++i) {
const size_t word_idx = i / 8;
const size_t bit_shift = (i % 8) * 8;
transformed[i] = static_cast<uint8_t>((words[word_idx] >> bit_shift) & 0xFFULL);
}
return apply_inverse_transform(transformed, header.type);
}
} // namespace igdc
