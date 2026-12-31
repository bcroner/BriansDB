#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace igdc {

namespace enwik_detail {

constexpr std::array<std::string_view, 32> kWikiTokens = {{
    "  <page>\n    <title>", "</title>\n    <id>", "</id>\n    <revision>\n      <id>",
    "</id>\n      <timestamp>", "</timestamp>\n      <contributor>\n        <username>",
    "</username>\n        <id>", "</id>\n      </contributor>\n      <text xml:space=\"preserve\">",
    "</text>\n    </revision>\n  </page>\n", "      <minor />\n", "      <comment>",
    "</comment>\n", "[[Category:", "]]\n", "{{cite ", " | ", "http://", "www.",
    "&quot;", "&amp;", "&lt;", "&gt;", "'''", "''", "==", "===", "{{", "}}", "[[", "]]",
    " the ", " of ", " and "
}};

constexpr uint8_t kTokenBase = 0x80;
constexpr uint8_t kEscapeByte = 0xFF;
constexpr size_t kBwtBlockSize = 65536; // 64 KB blocks for fast O(N log N) sorting

inline std::vector<uint8_t> tokenize_xml(std::span<const uint8_t> in) {
    std::vector<uint8_t> out;
    out.reserve(in.size());
    size_t i = 0;
    while (i < in.size()) {
        bool matched = false;
        const uint8_t c = in[i];
        if (c == '<' || c == ' ' || c == '&' || c == '[' || c == '{' ||
            c == '=' || c == '\'' || c == 'h' || c == 'w' || c == ']' || c == '}') {
            for (size_t t = 0; t < kWikiTokens.size(); ++t) {
                const auto tok = kWikiTokens[t];
                if (i + tok.size() <= in.size() &&
                    std::memcmp(in.data() + i, tok.data(), tok.size()) == 0) {
                    out.push_back(static_cast<uint8_t>(kTokenBase + t));
                    i += tok.size();
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) {
            const uint8_t b = in[i++];
            if ((b >= kTokenBase && b < kTokenBase + kWikiTokens.size()) || b == kEscapeByte) {
                out.push_back(kEscapeByte);
            }
            out.push_back(b);
        }
    }
    return out;
}

inline std::vector<uint8_t> detokenize_xml(std::span<const uint8_t> in) {
    std::vector<uint8_t> out;
    out.reserve(in.size() * 2);
    size_t i = 0;
    while (i < in.size()) {
        const uint8_t b = in[i++];
        if (b == kEscapeByte && i < in.size()) {
            out.push_back(in[i++]);
        } else if (b >= kTokenBase && b < kTokenBase + kWikiTokens.size()) {
            const auto tok = kWikiTokens[b - kTokenBase];
            out.insert(out.end(), tok.begin(), tok.end());
        } else {
            out.push_back(b);
        }
    }
    return out;
}

// Sorts the n cyclic rotations of blk lexicographically, breaking ties between
// identical rotations by starting index. Prefix doubling: O(n log^2 n), and the
// same order as a direct comparison of whole rotations.
inline std::vector<uint32_t> sort_rotations(const uint8_t* blk, size_t n) {
    std::vector<uint32_t> sa(n), rank(n), tmp(n);
    std::iota(sa.begin(), sa.end(), 0);
    for (size_t i = 0; i < n; ++i) rank[i] = blk[i];
    for (size_t len = 1;; len <<= 1) {
        auto key2 = [&](uint32_t i) { return rank[(i + len) % n]; };
        auto less = [&](uint32_t a, uint32_t b) {
            if (rank[a] != rank[b]) return rank[a] < rank[b];
            return key2(a) < key2(b);
        };
        std::sort(sa.begin(), sa.end(), less);
        tmp[sa[0]] = 0;
        for (size_t i = 1; i < n; ++i) {
            tmp[sa[i]] = tmp[sa[i - 1]] + (less(sa[i - 1], sa[i]) ? 1U : 0U);
        }
        rank.swap(tmp);
        if (rank[sa[n - 1]] == n - 1 || len >= n) break;
    }
    // Identical rotations keep equal ranks: order them by index.
    std::stable_sort(sa.begin(), sa.end(), [&](uint32_t a, uint32_t b) {
        if (rank[a] != rank[b]) return rank[a] < rank[b];
        return a < b;
    });
    return sa;
}

// Forward Block-Wise BWT + Move-To-Front (MTF)
inline std::vector<uint8_t> forward_bwt_mtf(std::span<const uint8_t> in, size_t block = kBwtBlockSize) {
    std::vector<uint8_t> out;
    out.reserve(in.size() + (in.size() / block + 1) * 4);

    std::array<uint8_t, 256> mtf_table{};
    std::iota(mtf_table.begin(), mtf_table.end(), 0);

    for (size_t offset = 0; offset < in.size(); offset += block) {
        const size_t n = std::min(block, in.size() - offset);
        const uint8_t* blk = in.data() + offset;

        std::vector<uint32_t> sa = sort_rotations(blk, n);

        uint32_t primary_idx = 0;
        for (uint32_t i = 0; i < n; ++i) {
            if (sa[i] == 0) { primary_idx = i; break; }
        }

        // Write 4-byte primary index header for this block
        for (int b = 0; b < 4; ++b) {
            out.push_back(static_cast<uint8_t>((primary_idx >> (b * 8)) & 0xFFU));
        }

        // Emit BWT last-column passed directly through Move-To-Front
        for (size_t i = 0; i < n; ++i) {
            const uint8_t sym = blk[(sa[i] + n - 1) % n];
            uint8_t rank = 0;
            while (mtf_table[rank] != sym) ++rank;
            out.push_back(rank);
            if (rank > 0) {
                std::memmove(mtf_table.data() + 1, mtf_table.data(), rank);
                mtf_table[0] = sym;
            }
        }
    }
    return out;
}

// Inverse Move-To-Front (MTF) + Inverse Block-Wise BWT (LF-Mapping)
inline std::vector<uint8_t> inverse_bwt_mtf(std::span<const uint8_t> in, size_t expected_total, size_t block = kBwtBlockSize) {
    std::vector<uint8_t> out;
    out.reserve(std::min(expected_total, in.size()));

    std::array<uint8_t, 256> mtf_table{};
    std::iota(mtf_table.begin(), mtf_table.end(), 0);

    size_t cursor = 0;
    while (out.size() < expected_total && cursor + 4 <= in.size()) {
        uint32_t primary_idx = 0;
        for (int b = 0; b < 4; ++b) {
            primary_idx |= (static_cast<uint32_t>(in[cursor++]) << (b * 8));
        }

        const size_t n = std::min(block, expected_total - out.size());
        if (n > in.size() - cursor || primary_idx >= n) throw std::runtime_error("Invalid IGDC text archive: BWT block");
        std::vector<uint8_t> bwt_col(n);
        std::array<uint32_t, 256> counts{};

        for (size_t i = 0; i < n; ++i) {
            const uint8_t rank = in[cursor++];
            const uint8_t sym = mtf_table[rank];
            bwt_col[i] = sym;
            counts[sym]++;
            if (rank > 0) {
                std::memmove(mtf_table.data() + 1, mtf_table.data(), rank);
                mtf_table[0] = sym;
            }
        }

        // Build LF-mapping table in O(N)
        std::array<uint32_t, 256> start_pos{};
        uint32_t sum = 0;
        for (int c = 0; c < 256; ++c) {
            start_pos[c] = sum;
            sum += counts[c];
        }

        std::vector<uint32_t> lf(n);
        for (size_t i = 0; i < n; ++i) {
            lf[i] = start_pos[bwt_col[i]]++;
        }

        std::vector<uint8_t> restored_blk(n);
        uint32_t idx = primary_idx;
        for (size_t i = n; i > 0; --i) {
            restored_blk[i - 1] = bwt_col[idx];
            idx = lf[idx];
        }
        out.insert(out.end(), restored_blk.begin(), restored_blk.end());
    }
    return out;
}

} // namespace enwik_detail

// Default sort block for the text modes that store their block size (types 5
// and 6). Larger blocks find more repetition: on a 10 MB Wikipedia slice,
// 64 KB blocks give 36.8% and one 16 MiB block 27.2%.
constexpr size_t kTextBlockSize = size_t(1) << 24;

inline std::vector<uint8_t> forward_enwik_transform(std::span<const uint8_t> input) {
    std::vector<uint8_t> tok = enwik_detail::tokenize_xml(input);
    const uint64_t tok_len = static_cast<uint64_t>(tok.size());
    if (tok_len == 0) return {};

    std::vector<uint8_t> bwt_mtf = enwik_detail::forward_bwt_mtf(tok);
    const size_t n = bwt_mtf.size();
    const size_t plane_bytes = (n + 7) / 8;

    std::vector<uint8_t> out(16 + plane_bytes * 8, 0);
    for (int b = 0; b < 8; ++b) {
        out[b] = static_cast<uint8_t>((tok_len >> (b * 8)) & 0xFFULL);
        out[8 + b] = static_cast<uint8_t>((static_cast<uint64_t>(n) >> (b * 8)) & 0xFFULL);
    }

    uint8_t* planes = out.data() + 16;
    for (size_t i = 0; i < n; ++i) {
        const uint8_t val = bwt_mtf[i];
        const size_t dst_byte = i >> 3;
        const uint8_t dst_bit = static_cast<uint8_t>(1U << (i & 7U));
        for (int bit = 7; bit >= 0; --bit) {
            if ((val >> bit) & 1U) {
                planes[static_cast<size_t>(7 - bit) * plane_bytes + dst_byte] |= dst_bit;
            }
        }
    }
    return out;
}

inline std::vector<uint8_t> inverse_enwik_transform(std::span<const uint8_t> input) {
    if (input.size() < 16) return {};

    uint64_t tok_len = 0, n = 0;
    for (int b = 0; b < 8; ++b) {
        tok_len |= (static_cast<uint64_t>(input[b]) << (b * 8));
        n |= (static_cast<uint64_t>(input[8 + b]) << (b * 8));
    }
    if (n == 0) return {};
    if (n > (input.size() - 16) / 8 * 8) throw std::runtime_error("Invalid IGDC text archive: size");

    const size_t plane_bytes = static_cast<size_t>((n + 7) / 8);
    const uint8_t* planes = input.data() + 16;
    std::vector<uint8_t> bwt_mtf(static_cast<size_t>(n), 0);

    for (size_t i = 0; i < static_cast<size_t>(n); ++i) {
        const size_t src_byte = i >> 3;
        const uint8_t src_mask = static_cast<uint8_t>(1U << (i & 7U));
        uint8_t val = 0;
        for (int bit = 7; bit >= 0; --bit) {
            if (planes[static_cast<size_t>(7 - bit) * plane_bytes + src_byte] & src_mask) {
                val |= static_cast<uint8_t>(1U << bit);
            }
        }
        bwt_mtf[i] = val;
    }

    std::vector<uint8_t> tok = enwik_detail::inverse_bwt_mtf(bwt_mtf, static_cast<size_t>(tok_len));
    return enwik_detail::detokenize_xml(tok);
}

// Text mode with a stored block size (StreamType::Text). Header: token count
// (8 bytes), rank count (8), block size (4); then the rank stream as 8 bit
// planes, as in forward_enwik_transform.
inline std::vector<uint8_t> forward_text_transform(std::span<const uint8_t> input, size_t block = kTextBlockSize) {
    std::vector<uint8_t> tok = enwik_detail::tokenize_xml(input);
    const uint64_t tok_len = tok.size();
    if (tok_len == 0) return {};
    std::vector<uint8_t> bwt_mtf = enwik_detail::forward_bwt_mtf(tok, block);
    const size_t n = bwt_mtf.size();
    const size_t plane_bytes = (n + 7) / 8;
    std::vector<uint8_t> out(20 + plane_bytes * 8, 0);
    for (int b = 0; b < 8; ++b) {
        out[size_t(b)] = uint8_t(tok_len >> (b * 8));
        out[8 + size_t(b)] = uint8_t(uint64_t(n) >> (b * 8));
    }
    for (int b = 0; b < 4; ++b) out[16 + size_t(b)] = uint8_t(uint64_t(block) >> (b * 8));
    uint8_t* planes = out.data() + 20;
    for (size_t i = 0; i < n; ++i) {
        const uint8_t val = bwt_mtf[i];
        for (int bit = 7; bit >= 0; --bit)
            if ((val >> bit) & 1U) planes[size_t(7 - bit) * plane_bytes + (i >> 3)] |= uint8_t(1U << (i & 7U));
    }
    return out;
}

inline std::vector<uint8_t> inverse_text_transform(std::span<const uint8_t> input) {
    if (input.size() < 20) return {};
    uint64_t tok_len = 0, n = 0, block = 0;
    for (int b = 0; b < 8; ++b) {
        tok_len |= uint64_t(input[size_t(b)]) << (b * 8);
        n |= uint64_t(input[8 + size_t(b)]) << (b * 8);
    }
    for (int b = 0; b < 4; ++b) block |= uint64_t(input[16 + size_t(b)]) << (b * 8);
    if (n == 0 || block == 0) return {};
    if (n > (input.size() - 20) / 8 * 8) throw std::runtime_error("Invalid IGDC text archive: size");
    const size_t plane_bytes = size_t((n + 7) / 8);
    const uint8_t* planes = input.data() + 20;
    std::vector<uint8_t> bwt_mtf(size_t(n), 0);
    for (size_t i = 0; i < size_t(n); ++i) {
        uint8_t val = 0;
        for (int bit = 7; bit >= 0; --bit)
            if (planes[size_t(7 - bit) * plane_bytes + (i >> 3)] & uint8_t(1U << (i & 7U))) val |= uint8_t(1U << bit);
        bwt_mtf[i] = val;
    }
    std::vector<uint8_t> tok = enwik_detail::inverse_bwt_mtf(bwt_mtf, size_t(tok_len), size_t(block));
    return enwik_detail::detokenize_xml(tok);
}

} // namespace igdc
