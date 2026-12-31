#include "igdc.hpp"
#include "bit_vector.hpp"
#include "bit_ops.hpp"
#include "transforms.hpp"
#include "swap_codec.hpp"
#include "image_codec.hpp"
#include "text_cm.hpp"
#include "text_cm_whole.hpp"
#include "live_codec.hpp"
#include "fixup_coder.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

// IGDC archive format, version 2 (all integers little-endian):
//
//   ArchiveHeader          magic "IGDC", version, stream type, original size,
//                          compressed size
//   uint8  flags           bit 0: stored (payload is the raw input)
//                          bit 1: swap list is entropy coded (else raw indices)
//                          bit 2: misplaced 1s listed as a bitmap (else gaps)
//                          bit 3: misplaced 0s listed as a bitmap (else gaps)
//   -- the rest is present only when the stored bit is clear --
//   uint8  N               padded bit length L = 2^N
//   uint64 transformed_size  bytes after the forward transform
//   uint64 zero_count      number of 0-bits in the transformed data
//   uint64 fixup_count     misplaced bit pairs left after the swap phase
//   uint32 counts[N]       block swaps recorded per level (level i: k = N-1-i)
//   uint32 swap_bytes      size of the swap payload
//   uint32 ones_bytes      size of the misplaced-1 list
//   uint32 zeros_bytes     size of the misplaced-0 list
//   swap payload, misplaced-1 list, misplaced-0 list
//
// Encoding sorts the bit vector so that all zero_count 0-bits come first.
// Phase 1 records swaps of adjacent, aligned blocks of 2^k bits, coarse to fine.
// Phase 2 records the positions of the 1-bits still in the zero zone and of the
// 0-bits still in the one zone; exchanging them pairwise completes the sort.
// Decoding starts from the sorted vector, which zero_count alone determines,
// and undoes phase 2 and then the phase-1 swaps in reverse order.

namespace igdc {

namespace {

constexpr uint8_t kFlagStored = 1U;
constexpr uint8_t kFlagEntropySwaps = 2U;
constexpr uint8_t kFlagOnesBitmap = 4U;
constexpr uint8_t kFlagZerosBitmap = 8U;
constexpr uint8_t kFlagCodedFixups = 16U;  // fix-up lists arithmetic coded (fixup_coder.hpp)

// Bits needed to list m positions out of a range of `range` with Elias-gamma
// coded gaps, estimated as about 2*log2(mean gap) + 1 bits each.
double gap_list_bits_per_item(uint64_t range, uint64_t m) {
    if (m == 0) return 0.0;
    const double mean_gap = std::max(1.0, static_cast<double>(range) / static_cast<double>(m));
    return 2.0 * std::log2(mean_gap) + 1.0;
}

// Encodes an ascending list of positions inside [base, base + range) either as
// Elias-gamma gaps or as a bitmap over the range, whichever is smaller.
std::vector<uint8_t> encode_positions(const std::vector<uint64_t>& pos,
                                      uint64_t base, uint64_t range, bool& as_bitmap) {
    BitWriter gaps;
    uint64_t prev = base;
    bool first = true;
    for (uint64_t p : pos) {
        const uint64_t gap = first ? (p - base + 1) : (p - prev);
        gaps.write_gamma(gap);
        prev = p;
        first = false;
    }
    const uint64_t bitmap_bytes = (range + 7) / 8;
    if (gaps.bytes.size() <= bitmap_bytes) {
        as_bitmap = false;
        return gaps.bytes;
    }
    as_bitmap = true;
    std::vector<uint8_t> bm(static_cast<size_t>(bitmap_bytes), 0);
    for (uint64_t p : pos) {
        const uint64_t r = p - base;
        bm[static_cast<size_t>(r >> 3)] |= static_cast<uint8_t>(1U << (r & 7U));
    }
    return bm;
}

std::vector<uint64_t> decode_positions(std::span<const uint8_t> data, uint64_t base,
                                       uint64_t range, uint64_t m, bool as_bitmap) {
    if (m > range || (as_bitmap && data.size() < (range + 7) / 8))
        throw std::runtime_error("Invalid IGDC archive: fix-up list size");
    std::vector<uint64_t> pos;
    pos.reserve(static_cast<size_t>(std::min<uint64_t>(m, data.size() * 8)));
    if (as_bitmap) {
        for (uint64_t r = 0; r < range && pos.size() < m; ++r) {
            if (data[static_cast<size_t>(r >> 3)] & (1U << (r & 7U))) pos.push_back(base + r);
        }
    } else {
        BitReader reader{data, 0};
        uint64_t prev = base;
        for (uint64_t i = 0; i < m; ++i) {
            const uint64_t gap = reader.read_gamma();
            prev = (i == 0) ? (base + gap - 1) : (prev + gap);
            pos.push_back(prev);
        }
    }
    if (pos.size() != m) throw std::runtime_error("Invalid IGDC archive: fix-up list too short");
    for (uint64_t p : pos) {
        if (p < base || p >= base + range) throw std::runtime_error("Invalid IGDC archive: fix-up position out of range");
    }
    return pos;
}

template <typename T>
void put(std::vector<uint8_t>& out, const T& v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof(T));
}

template <typename T>
T get(std::span<const uint8_t> in, size_t& cursor) {
    if (cursor + sizeof(T) > in.size()) throw std::runtime_error("Invalid IGDC archive: truncated");
    T v{};
    std::memcpy(&v, in.data() + cursor, sizeof(T));
    cursor += sizeof(T);
    return v;
}

std::vector<uint8_t> stored_archive(std::span<const uint8_t> input, ArchiveHeader header) {
    std::vector<uint8_t> out;
    out.reserve(sizeof(ArchiveHeader) + 1 + input.size());
    header.compressed_size = sizeof(ArchiveHeader) + 1 + input.size();
    put(out, header);
    out.push_back(kFlagStored);
    out.insert(out.end(), input.begin(), input.end());
    return out;
}

} // namespace

std::vector<uint8_t> compress(std::span<const uint8_t> input, StreamType type) {
    return compress(input, type, CodingHint{});
}

std::vector<uint8_t> decompress(std::span<const uint8_t> archive) {
    return decompress(archive, CodingHint{});
}

std::vector<uint8_t> compress(std::span<const uint8_t> input, StreamType type, const CodingHint& hint) {
    if (type == StreamType::Image) return image::compress(input);
    if (type == StreamType::ImageMax) return image::compress(input, true);
    if (type == StreamType::ImageLive) return live::compress_image(input);
    if (type == StreamType::TextCM) return text_cm::compress(input);
    if (type == StreamType::TextCMWhole) return text_cm_whole::compress(input);
    ArchiveHeader header{};
    header.type = type;
    header.original_size = input.size();

    if (input.empty()) {
        return stored_archive(input, header);
    }

    const std::vector<uint8_t> transformed = apply_forward_transform(input, type);
    if (transformed.empty() || transformed.size() > (1ULL << 29)) {
        // Empty transform output cannot happen for non-empty input; very large
        // inputs (over 512 MiB) exceed the 32-bit block index and are stored.
        return stored_archive(input, header);
    }

    PreparedBitVector pbv = prepare_bit_vector(transformed);
    const uint64_t L = pbv.stats.padded_bit_length;
    const uint32_t N = static_cast<uint32_t>(std::countr_zero(L));
    const uint64_t zero_count = pbv.stats.zero_count;

    PrefixPopcount pop_table;
    pop_table.build(pbv.words);

    std::vector<uint32_t> counts(N, 0);
    std::vector<std::vector<uint32_t>> level_swaps(N);

    // Phase 1: hierarchical block swaps, coarse (k = N-1) to fine (k = 1).
    for (int32_t k = static_cast<int32_t>(N) - 1; k >= 1; --k) {
        const uint32_t uk = static_cast<uint32_t>(k);
        const uint32_t level_idx = (N - 1U) - uk;
        const uint32_t index_bits = N - uk;
        const uint64_t num_blocks = 1ULL << index_bits;

        while (true) {
            const auto [first_one, last_zero] = find_active_bounds(pbv.words, L);
            if (first_one >= zero_count || first_one >= last_zero) {
                break;  // already sorted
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

            // Cost check: a swap costs about index_bits to record and removes
            // best_gain_k misplaced pairs, each of which would otherwise cost
            // about two fix-up list entries in phase 2.
            const uint64_t misplaced = pop_table.count_ones_range(pbv.words, 0, zero_count);
            const double pair_bits =
                gap_list_bits_per_item(zero_count, misplaced) +
                gap_list_bits_per_item(L - zero_count, misplaced);
            if (static_cast<double>(best_gain_k) * pair_bits <= static_cast<double>(index_bits)) {
                break;
            }

            // Defer to the next finer level when it offers more gain per
            // recorded bit (the original heuristic, kept unchanged).
            const uint32_t lower_k = uk - 1U;
            const uint32_t lower_index_bits = N - lower_k;
            const uint64_t lower_blocks = 1ULL << lower_index_bits;
            const uint64_t low_start = (first_one >> lower_k);
            const uint64_t low_end = std::min(lower_blocks - 1ULL, (last_zero >> lower_k) + 1ULL);
            int64_t best_gain_lower = 0;
            for (uint64_t j = low_start; j < low_end; ++j) {
                const int64_t g_low = evaluate_swap_gain_fast(
                    pbv.words, pop_table, lower_k, static_cast<uint32_t>(j), zero_count);
                if (g_low > best_gain_lower) best_gain_lower = g_low;
            }
            if (best_gain_lower * static_cast<int64_t>(index_bits) >
                best_gain_k * static_cast<int64_t>(lower_index_bits)) {
                break;
            }

            swap_adjacent_blocks(pbv.words, &pop_table, uk, best_idx_k);
            level_swaps[level_idx].push_back(best_idx_k);
            counts[level_idx]++;
        }
    }

    // Phase 2: list the remaining misplaced bits. The i-th 1 in the zero zone
    // is exchanged with the i-th 0 in the one zone; after that the vector is
    // sorted, so every bit the decoder needs is in the archive.
    std::vector<uint64_t> ones_in_zero_zone, zeros_in_one_zone;
    for (uint64_t p = 0; p < zero_count; ++p) {
        if (get_bit(pbv.words, p)) ones_in_zero_zone.push_back(p);
    }
    for (uint64_t p = zero_count; p < L; ++p) {
        if (!get_bit(pbv.words, p)) zeros_in_one_zone.push_back(p);
    }
    if (ones_in_zero_zone.size() != zeros_in_one_zone.size()) {
        throw std::logic_error("IGDC internal error: unbalanced fix-up lists");
    }
    const uint64_t fixup_count = ones_in_zero_zone.size();

    bool ones_bitmap = false, zeros_bitmap = false;
    std::vector<uint8_t> ones_bytes =
        encode_positions(ones_in_zero_zone, 0, zero_count, ones_bitmap);
    std::vector<uint8_t> zeros_bytes =
        encode_positions(zeros_in_one_zone, zero_count, L - zero_count, zeros_bitmap);

    // Alternative: code both lists with the adaptive context model; keep the smaller.
    std::vector<uint8_t> coded = fixup::encode(pbv.words, L, zero_count, hint.row_bits, hint.side);
    const bool use_coded = coded.size() + 5 < ones_bytes.size() + zeros_bytes.size();

    BitWriter raw_writer;
    for (uint32_t level_idx = 0; level_idx < N; ++level_idx) {
        const uint32_t uk = (N - 1U) - level_idx;
        const uint32_t index_bits = N - uk;
        for (uint32_t swap_idx : level_swaps[level_idx]) raw_writer.write(swap_idx, index_bits);
    }
    const std::vector<uint8_t> entropy_bytes = encode_swaps_entropy(level_swaps);
    const bool use_entropy = entropy_bytes.size() < raw_writer.bytes.size();
    const std::vector<uint8_t>& swap_payload = use_entropy ? entropy_bytes : raw_writer.bytes;

    uint8_t flags = 0;
    if (use_entropy) flags |= kFlagEntropySwaps;
    if (ones_bitmap) flags |= kFlagOnesBitmap;
    if (zeros_bitmap) flags |= kFlagZerosBitmap;
    if (use_coded) {
        flags = static_cast<uint8_t>((flags & kFlagEntropySwaps) | kFlagCodedFixups);
        ones_bytes = std::move(coded);
        zeros_bytes.clear();
    }

    std::vector<uint8_t> archive;
    put(archive, header);
    archive.push_back(flags);
    archive.push_back(static_cast<uint8_t>(N));
    put(archive, static_cast<uint64_t>(transformed.size()));
    put(archive, zero_count);
    put(archive, fixup_count);
    for (uint32_t c : counts) put(archive, c);
    put(archive, static_cast<uint32_t>(swap_payload.size()));
    put(archive, static_cast<uint32_t>(ones_bytes.size()));
    put(archive, static_cast<uint32_t>(zeros_bytes.size()));
    if (use_coded) {
        put(archive, hint.row_bits);
        archive.push_back(hint.side.empty() ? 0 : 1);
    }
    archive.insert(archive.end(), swap_payload.begin(), swap_payload.end());
    archive.insert(archive.end(), ones_bytes.begin(), ones_bytes.end());
    archive.insert(archive.end(), zeros_bytes.begin(), zeros_bytes.end());

    // Never expand by more than the stored-mode overhead.
    if (archive.size() >= sizeof(ArchiveHeader) + 1 + input.size()) {
        return stored_archive(input, header);
    }
    header.compressed_size = archive.size();
    std::memcpy(archive.data(), &header, sizeof(ArchiveHeader));
    return archive;
}

std::vector<uint8_t> decompress(std::span<const uint8_t> archive, const CodingHint& hint) {
    size_t cursor = 0;
    const ArchiveHeader header = get<ArchiveHeader>(archive, cursor);
    if (std::memcmp(header.magic, "IGDC", 4) != 0) {
        throw std::runtime_error("Invalid IGDC archive: bad magic bytes");
    }
    if (header.version != 2) {
        throw std::runtime_error("Unsupported IGDC archive version");
    }
    if (header.type == StreamType::Image) return image::decompress(archive);
    if (header.type == StreamType::TextCM) return text_cm::decompress(archive);
    if (header.type == StreamType::TextCMWhole) return text_cm_whole::decompress(archive);
    if (header.type == StreamType::ImageLive) return live::decompress_image(archive);
    const uint8_t flags = get<uint8_t>(archive, cursor);

    if (flags & kFlagStored) {
        if (archive.size() - cursor != header.original_size) {
            throw std::runtime_error("Invalid IGDC archive: stored size mismatch");
        }
        return std::vector<uint8_t>(archive.begin() + static_cast<std::ptrdiff_t>(cursor), archive.end());
    }

    const uint8_t N = get<uint8_t>(archive, cursor);
    if (N == 0 || N > 32) throw std::runtime_error("Invalid IGDC archive: bad bit length");
    const uint64_t transformed_size = get<uint64_t>(archive, cursor);
    const uint64_t zero_count = get<uint64_t>(archive, cursor);
    const uint64_t fixup_count = get<uint64_t>(archive, cursor);
    std::vector<uint32_t> counts(N);
    for (auto& c : counts) c = get<uint32_t>(archive, cursor);
    const uint32_t swap_bytes = get<uint32_t>(archive, cursor);
    const uint32_t ones_bytes = get<uint32_t>(archive, cursor);
    const uint32_t zeros_bytes = get<uint32_t>(archive, cursor);
    uint32_t row_bits = 0;
    bool uses_side = false;
    if (flags & kFlagCodedFixups) {
        row_bits = get<uint32_t>(archive, cursor);
        uses_side = get<uint8_t>(archive, cursor) != 0;
        if (uses_side && hint.side.empty())
            throw std::runtime_error("IGDC archive needs side information to decode");
    }

    const uint64_t L = 1ULL << N;
    if (transformed_size > L / 8 || zero_count > L ||
        static_cast<uint64_t>(swap_bytes) + ones_bytes + zeros_bytes > archive.size() - cursor) {
        throw std::runtime_error("Invalid IGDC archive: inconsistent sizes");
    }
    const auto swap_span = archive.subspan(cursor, swap_bytes);
    const auto ones_span = archive.subspan(cursor + swap_bytes, ones_bytes);
    const auto zeros_span = archive.subspan(cursor + swap_bytes + ones_bytes, zeros_bytes);

    std::vector<std::vector<uint32_t>> level_swaps(N);
    if (flags & kFlagEntropySwaps) {
        level_swaps = decode_swaps_entropy(swap_span, counts);
    } else {
        BitReader reader{swap_span, 0};
        for (uint32_t level_idx = 0; level_idx < N; ++level_idx) {
            const uint32_t uk = (N - 1U) - level_idx;
            const uint32_t index_bits = N - uk;
            if (uint64_t(counts[level_idx]) * index_bits > uint64_t(swap_bytes) * 8)
                throw std::runtime_error("Invalid IGDC archive: swap count");
            level_swaps[level_idx].resize(counts[level_idx]);
            for (uint32_t s = 0; s < counts[level_idx]; ++s) {
                level_swaps[level_idx][s] = reader.read(index_bits);
            }
        }
    }

    // Start from the sorted vector: zero_count 0s, then 1s.
    const size_t num_words = static_cast<size_t>((L + 63ULL) / 64ULL);
    std::vector<uint64_t> words(num_words, ~0ULL);
    for (uint64_t pos = 0; pos < zero_count; ++pos) set_bit(words, pos, 0ULL);

    // Undo phase 2.
    if (flags & kFlagCodedFixups) {
        fixup::decode(ones_span, words, L, zero_count, row_bits,
                      uses_side ? hint.side : std::span<const uint8_t>{});
    } else {
    const auto ones_pos = decode_positions(ones_span, 0, zero_count, fixup_count,
                                           (flags & kFlagOnesBitmap) != 0);
    const auto zeros_pos = decode_positions(zeros_span, zero_count, L - zero_count, fixup_count,
                                            (flags & kFlagZerosBitmap) != 0);
    for (uint64_t p : ones_pos) set_bit(words, p, 1ULL);
    for (uint64_t p : zeros_pos) set_bit(words, p, 0ULL);
    }

    // Undo phase 1: finest level first, each level's swaps in reverse order.
    for (int32_t level_idx = static_cast<int32_t>(N) - 1; level_idx >= 0; --level_idx) {
        const uint32_t uk = (N - 1U) - static_cast<uint32_t>(level_idx);
        const uint64_t blocks = 1ULL << (N - uk);
        const auto& swaps = level_swaps[static_cast<size_t>(level_idx)];
        for (auto it = swaps.rbegin(); it != swaps.rend(); ++it) {
            if (*it + 1ULL >= blocks) throw std::runtime_error("Invalid IGDC archive: swap index out of range");
            swap_adjacent_blocks(words, nullptr, uk, *it);
        }
    }

    std::vector<uint8_t> transformed(static_cast<size_t>(transformed_size));
    for (size_t i = 0; i < transformed.size(); ++i) {
        transformed[i] = static_cast<uint8_t>((words[i / 8] >> ((i % 8) * 8)) & 0xFFULL);
    }

    std::vector<uint8_t> out = apply_inverse_transform(transformed, header.type);
    if (out.size() != header.original_size) {
        throw std::runtime_error("IGDC decode error: size mismatch after inverse transform");
    }
    return out;
}

} // namespace igdc
