#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace igdc {

namespace enwik_detail {

// High-frequency Wikipedia XML & MediaWiki markup tokens mapped to 0x80..0x9F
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

inline std::vector<uint8_t> tokenize_xml(std::span<const uint8_t> in) {
    std::vector<uint8_t> out;
    out.reserve(in.size());

    size_t i = 0;
    while (i < in.size()) {
        bool matched = false;
        if (in[i] == '<' || in[i] == ' ' || in[i] == '&' || in[i] == '[' ||
            in[i] == '{' || in[i] == '=' || in[i] == '\'' || in[i] == 'h' ||
            in[i] == 'w' || in[i] == ']' || in[i] == '}') {
            for (size_t t = 0; t < kWikiTokens.size(); ++t) {
                const auto tok = kWikiTokens[t];
                if (i + tok.size() <= in.size() &&
                    std::string_view(reinterpret_cast<const char*>(in.data() + i), tok.size()) == tok) {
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

} // namespace enwik_detail

// Forward --enwik transform: XML/Wiki Tokenization + MSB-to-LSB Bit-Plane Grouping
inline std::vector<uint8_t> forward_enwik_transform(std::span<const uint8_t> input) {
    std::vector<uint8_t> tok = enwik_detail::tokenize_xml(input);
    const size_t n = tok.size();
    if (n == 0) return tok;

    // Group bits by significance (bit 7 first, down to bit 0) so IGDC sees massive 0-runs
    const size_t plane_bytes = (n + 7) / 8;
    std::vector<uint8_t> out(sizeof(uint64_t) + plane_bytes * 8, 0);

    const uint64_t orig_tok_len = static_cast<uint64_t>(n);
    for (int b = 0; b < 8; ++b) out[b] = static_cast<uint8_t>((orig_tok_len >> (b * 8)) & 0xFFULL);

    uint8_t* planes = out.data() + sizeof(uint64_t);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t byte_val = tok[i];
        const size_t dst_byte = i >> 3;
        const uint8_t dst_bit = static_cast<uint8_t>(1U << (i & 7U));
        for (int bit = 7; bit >= 0; --bit) {
            if ((byte_val >> bit) & 1U) {
                const size_t plane_idx = static_cast<size_t>(7 - bit);
                planes[plane_idx * plane_bytes + dst_byte] |= dst_bit;
            }
        }
    }
    return out;
}

// Inverse --enwik transform: Reconstruct bytes from Bit-Planes + Detokenize XML/Wiki
inline std::vector<uint8_t> inverse_enwik_transform(std::span<const uint8_t> input) {
    if (input.size() < sizeof(uint64_t)) return {};

    uint64_t n = 0;
    for (int b = 0; b < 8; ++b) n |= (static_cast<uint64_t>(input[b]) << (b * 8));
    if (n == 0) return {};

    const size_t plane_bytes = static_cast<size_t>((n + 7) / 8);
    const uint8_t* planes = input.data() + sizeof(uint64_t);
    std::vector<uint8_t> tok(static_cast<size_t>(n), 0);

    for (size_t i = 0; i < static_cast<size_t>(n); ++i) {
        const size_t src_byte = i >> 3;
        const uint8_t src_mask = static_cast<uint8_t>(1U << (i & 7U));
        uint8_t byte_val = 0;
        for (int bit = 7; bit >= 0; --bit) {
            const size_t plane_idx = static_cast<size_t>(7 - bit);
            if (planes[plane_idx * plane_bytes + src_byte] & src_mask) {
                byte_val |= static_cast<uint8_t>(1U << bit);
            }
        }
        tok[i] = byte_val;
    }

    return enwik_detail::detokenize_xml(tok);
}

} // namespace igdc
