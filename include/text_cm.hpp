#pragma once
// StreamType::TextCM: the text front end (XML tokens, BWT with a stored block
// size, move-to-front) followed by a context-model arithmetic coder for the
// move-to-front ranks, in place of the bit-plane IGDC coder.
//
// Each rank is binarized as: is it 0? is it 1? otherwise an 8-bit tree for
// rank - 2. Every binary decision is predicted by hashed contexts (the run of
// zeros so far, the previous ranks), a gated linear mixer and an APM, and
// coded with a 32-bit binary arithmetic coder.
//
// Archive: ArchiveHeader, token count (8), block size (4), block count (4),
// one 4-byte BWT primary index per block, rank count (8), coded ranks.

#include "igdc.hpp"
#include "enwik_transform.hpp"
#include "cm_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace igdc::text_cm {

namespace detail {

using cm::hmix;
using Model = cm::Model<7>;
using Coder = cm::Coder;

inline int bucket(uint32_t r) { return r < 4 ? int(r) : r < 8 ? 4 : r < 16 ? 5 : r < 32 ? 6 : 7; }
inline int zbucket(uint32_t z) { return z < 4 ? int(z) : z < 8 ? 4 : z < 16 ? 5 : z < 64 ? 6 : 7; }

// Codes n ranks (encode: d holds them; decode: fills d).
inline void code_ranks(std::vector<uint8_t>& d, size_t n, Coder& C) {
    auto M = std::make_unique<Model>(cm::table_bits_for(n));
    uint32_t p1 = 0, p2 = 0, p3 = 0, zr = 0, lnz = 0;
    if (C.mode == 2) d.assign(n, 0);
    uint32_t h[7];
    for (size_t i = 0; i < n; ++i) {
        const uint32_t r = d[i];
        const uint32_t base = uint32_t(zbucket(zr)) << 8 | uint32_t(bucket(p1)) << 4 | uint32_t(bucket(p2));
        auto bitc = [&](uint32_t node, int bit) {
            h[0] = hmix(node, 1);
            h[1] = hmix(hmix(node, zr < 255 ? zr : 255), 2);
            h[2] = hmix(hmix(node, p1), 3);
            h[3] = hmix(hmix(hmix(node, p1), p2), 4);
            h[4] = hmix(hmix(hmix(hmix(node, p1), p2), p3), 5);
            h[5] = hmix(hmix(hmix(node, uint32_t(zbucket(zr))), lnz), 6);
            h[6] = hmix(hmix(node, base), 7);
            const int set = int(node < 3 ? node : 3) << 8 | (zbucket(zr) << 3 | bucket(p1));
            const int p = M->p(h, set & 1023, int(hmix(node, base) >> 22));
            bit = C.code(bit, p);
            M->update(bit);
            return bit;
        };
        uint32_t v;
        if (bitc(0, r == 0)) v = 0;
        else if (bitc(1, r == 1)) v = 1;
        else {
            uint32_t node = 1;
            const uint32_t x = r - 2;
            for (int j = 7; j >= 0; --j) node = node << 1 | uint32_t(bitc(0x100 | node, int((x >> j) & 1)));
            v = (node & 255) + 2;
        }
        if (C.mode == 2) d[i] = uint8_t(v);
        p3 = p2; p2 = p1; p1 = v;
        if (v == 0) ++zr; else { zr = 0; lnz = v; }
    }
}

template <class T> void put(std::vector<uint8_t>& o, T v) { for (size_t b = 0; b < sizeof(T); ++b) o.push_back(uint8_t(uint64_t(v) >> (8 * b))); }
template <class T> T take(std::span<const uint8_t> a, size_t& at) {
    if (at + sizeof(T) > a.size()) throw std::runtime_error("Invalid IGDC TextCM archive: truncated");
    uint64_t v = 0;
    for (size_t b = 0; b < sizeof(T); ++b) v |= uint64_t(a[at + b]) << (8 * b);
    at += sizeof(T);
    return T(v);
}

} // namespace detail

inline std::vector<uint8_t> compress(std::span<const uint8_t> input, size_t block = kTextBlockSize) {
    using namespace detail;
    ArchiveHeader header{};
    header.type = StreamType::TextCM;
    header.original_size = input.size();
    std::vector<uint8_t> out(sizeof(ArchiveHeader));
    const std::vector<uint8_t> tok = enwik_detail::tokenize_xml(input);
    const std::vector<uint8_t> stream = tok.empty() ? std::vector<uint8_t>{} : enwik_detail::forward_bwt_mtf(tok, block);
    // split the stream into per-block primary indices and the ranks
    std::vector<uint32_t> prim;
    std::vector<uint8_t> ranks;
    ranks.reserve(tok.size());
    for (size_t off = 0, at = 0; off < tok.size(); off += block) {
        const size_t n = std::min(block, tok.size() - off);
        uint32_t pi = 0;
        for (int b = 0; b < 4; ++b) pi |= uint32_t(stream[at++]) << (8 * b);
        prim.push_back(pi);
        ranks.insert(ranks.end(), stream.begin() + std::ptrdiff_t(at), stream.begin() + std::ptrdiff_t(at + n));
        at += n;
    }
    put<uint64_t>(out, tok.size());
    put<uint32_t>(out, uint32_t(block));
    put<uint32_t>(out, uint32_t(prim.size()));
    for (uint32_t p : prim) put<uint32_t>(out, p);
    put<uint64_t>(out, ranks.size());
    Coder C;
    code_ranks(ranks, ranks.size(), C);
    C.flush();
    out.insert(out.end(), C.out.begin(), C.out.end());
    header.compressed_size = out.size();
    std::memcpy(out.data(), &header, sizeof header);
    return out;
}

inline std::vector<uint8_t> decompress(std::span<const uint8_t> archive) {
    using namespace detail;
    ArchiveHeader header{};
    if (archive.size() < sizeof header) throw std::runtime_error("Invalid IGDC TextCM archive: truncated");
    std::memcpy(&header, archive.data(), sizeof header);
    size_t at = sizeof header;
    const uint64_t tok_len = take<uint64_t>(archive, at);
    const size_t block = take<uint32_t>(archive, at);
    const uint32_t nblk = take<uint32_t>(archive, at);
    if (block == 0 && tok_len > 0) throw std::runtime_error("Invalid IGDC TextCM archive: block size 0");
    if (nblk != (tok_len ? (tok_len - 1) / block + 1 : 0) || nblk > (archive.size() - at) / 4)
        throw std::runtime_error("Invalid IGDC TextCM archive: block count");
    std::vector<uint32_t> prim(nblk);
    for (auto& p : prim) p = take<uint32_t>(archive, at);
    const uint64_t n = take<uint64_t>(archive, at);
    if (n != tok_len) throw std::runtime_error("Invalid IGDC TextCM archive: inconsistent sizes");
    Coder C;
    C.start_decode(archive.subspan(at));
    std::vector<uint8_t> ranks;
    code_ranks(ranks, size_t(n), C);
    std::vector<uint8_t> stream;
    stream.reserve(ranks.size() + prim.size() * 4);
    size_t at_r = 0;
    for (uint32_t k = 0; k < nblk; ++k) {
        const size_t len = std::min<size_t>(block, size_t(tok_len) - size_t(k) * block);
        for (int b = 0; b < 4; ++b) stream.push_back(uint8_t(prim[k] >> (8 * b)));
        stream.insert(stream.end(), ranks.begin() + std::ptrdiff_t(at_r), ranks.begin() + std::ptrdiff_t(at_r + len));
        at_r += len;
    }
    const std::vector<uint8_t> tok = enwik_detail::inverse_bwt_mtf(stream, size_t(tok_len), block);
    std::vector<uint8_t> res = enwik_detail::detokenize_xml(tok);
    if (res.size() != header.original_size) throw std::runtime_error("Invalid IGDC TextCM archive: size mismatch");
    return res;
}

} // namespace igdc::text_cm
