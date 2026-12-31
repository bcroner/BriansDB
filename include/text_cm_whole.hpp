#pragma once
// StreamType::TextCMWhole: the TextCM pipeline (XML tokens, BWT, move-to-front,
// context-model coder for the ranks) with the BWT taken over the whole input
// as one block, so every repeat anywhere in the file is sorted together.
//
// The BWT is a suffix-array BWT from libsais (third_party/libsais, Apache-2.0):
// linear time, and about 5 bytes of memory per input byte (the 1 GB enwik9 is
// about 6 GB at its peak, under the Hutter Prize's 10 GB). If one block would
// not fit the memory budget, the input is split into the fewest equal blocks
// that do (two 500 MB blocks for 1 GB at a 5 GB budget). The decoder uses
// libsais_unbwt.
//
// Archive: ArchiveHeader, token count (8), block size (8), block count (4),
// per block: BWT primary index (4); rank count (8), coded ranks. Ranks are
// coded with the TextCM model, with tables of up to 2^24 slots.

#include "igdc.hpp"
#include "enwik_transform.hpp"
#include "text_cm.hpp"

#include "../third_party/libsais/libsais.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace igdc::text_cm_whole {

// Bytes of working memory the BWT of an n-byte block needs besides the
// tokens: the output column (n) and libsais' suffix array (4n).
inline size_t bwt_memory(size_t n) { return 5 * n; }

// The block size: the whole input, unless that would exceed the memory budget.
inline size_t choose_block(size_t n, size_t budget) {
    if (n == 0) return 1;
    for (size_t k = 1;; ++k) {
        const size_t b = (n + k - 1) / k;
        if (bwt_memory(b) <= budget || b <= (size_t(1) << 20)) return b;
    }
}

namespace detail {
using text_cm::detail::put;
using text_cm::detail::take;

inline void mtf_encode(uint8_t* d, size_t n) {
    std::array<uint8_t, 256> t{};
    std::iota(t.begin(), t.end(), 0);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t s = d[i];
        uint8_t r = 0;
        while (t[r] != s) ++r;
        if (r) { std::memmove(t.data() + 1, t.data(), r); t[0] = s; }
        d[i] = r;
    }
}
inline void mtf_decode(uint8_t* d, size_t n) {
    std::array<uint8_t, 256> t{};
    std::iota(t.begin(), t.end(), 0);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t r = d[i], s = t[r];
        if (r) { std::memmove(t.data() + 1, t.data(), r); t[0] = s; }
        d[i] = s;
    }
}

// Ranks coded as in TextCM, with larger hash tables for large inputs.
inline void code_ranks(std::vector<uint8_t>& d, size_t n, cm::Coder& C) {
    using Model = cm::Model<7>;
    using cm::hmix;
    using text_cm::detail::bucket;
    using text_cm::detail::zbucket;
    auto M = std::make_unique<Model>(cm::table_bits_for(n, 24));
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
}  // namespace detail

// budget: bytes the BWT may use (default 5 GB: one block up to 1 GB).
inline std::vector<uint8_t> compress(std::span<const uint8_t> input, size_t budget = size_t(5) << 30) {
    using namespace detail;
    ArchiveHeader header{};
    header.type = StreamType::TextCMWhole;
    header.original_size = input.size();
    std::vector<uint8_t> out(sizeof(ArchiveHeader));
    std::vector<uint8_t> ranks;   // tokens, then their BWT and move-to-front ranks, block by block
    {
        std::vector<uint8_t> tok = enwik_detail::tokenize_xml(input);
        const size_t n = tok.size();
        if (n > size_t(INT32_MAX)) throw std::runtime_error("IGDC TextCMWhole: input over 2 GB");
        const size_t block = choose_block(n, budget);
        put<uint64_t>(out, n);
        put<uint64_t>(out, block);
        const uint32_t nblk = n ? uint32_t((n + block - 1) / block) : 0;
        put<uint32_t>(out, nblk);
        ranks.resize(n);
        {
            std::vector<int32_t> A(std::min(block, n) + 1);
            for (size_t off = 0; off < n; off += block) {
                const size_t len = std::min(block, n - off);
                const int32_t pi = libsais_bwt(tok.data() + off, ranks.data() + off, A.data(), int32_t(len), 0, nullptr);
                if (pi < 0) throw std::runtime_error("IGDC TextCMWhole: libsais_bwt failed");
                put<uint32_t>(out, uint32_t(pi));
            }
        }
    }
    mtf_encode(ranks.data(), ranks.size());
    put<uint64_t>(out, ranks.size());
    cm::Coder C;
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
    if (archive.size() < sizeof header) throw std::runtime_error("Invalid IGDC TextCMWhole archive: truncated");
    std::memcpy(&header, archive.data(), sizeof header);
    size_t at = sizeof header;
    const uint64_t n = take<uint64_t>(archive, at);
    const uint64_t block = take<uint64_t>(archive, at);
    const uint32_t nblk = take<uint32_t>(archive, at);
    if (n > uint64_t(INT32_MAX) || (n && (block == 0 || nblk != (n + block - 1) / block)))
        throw std::runtime_error("Invalid IGDC TextCMWhole archive: bad sizes");
    if (nblk > (archive.size() - at) / 4) throw std::runtime_error("Invalid IGDC TextCMWhole archive: block count");
    std::vector<uint32_t> prim(nblk);
    for (auto& p : prim) p = take<uint32_t>(archive, at);
    if (take<uint64_t>(archive, at) != n) throw std::runtime_error("Invalid IGDC TextCMWhole archive: inconsistent sizes");
    std::vector<uint8_t> col;
    {
        cm::Coder C;
        C.start_decode(archive.subspan(at));
        code_ranks(col, size_t(n), C);
    }
    mtf_decode(col.data(), col.size());
    std::vector<uint8_t> tok(static_cast<size_t>(n));
    {
        std::vector<int32_t> A(size_t(std::min<uint64_t>(block, n)) + 1);
        for (uint32_t k = 0; k < nblk; ++k) {
            const size_t off = size_t(k) * size_t(block), len = std::min<size_t>(size_t(block), size_t(n) - off);
            if (prim[k] > len || libsais_unbwt(col.data() + off, tok.data() + off, A.data(), int32_t(len), nullptr, int32_t(prim[k])) != 0)
                throw std::runtime_error("Invalid IGDC TextCMWhole archive: BWT index");
        }
    }
    std::vector<uint8_t>().swap(col);
    std::vector<uint8_t> res = enwik_detail::detokenize_xml(tok);
    if (res.size() != header.original_size) throw std::runtime_error("Invalid IGDC TextCMWhole archive: size mismatch");
    return res;
}

}  // namespace igdc::text_cm_whole
