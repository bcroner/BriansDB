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

inline const int* stretch_table() {
    static int t[4096];
    static bool init = false;
    if (!init) {
        auto sq = [](int d) { d = std::clamp(d, -2047, 2047); return int(4096.0 / (1.0 + std::exp(-d / 256.0))); };
        int pi = 0;
        for (int x = -2047; x <= 2047; ++x) {
            const int v = sq(x);
            for (int j = pi; j <= v && j < 4096; ++j) t[j] = x;
            pi = v + 1;
        }
        for (int j = pi; j < 4096; ++j) t[j] = 2047;
        init = true;
    }
    return t;
}
inline int squash(int d) { d = std::clamp(d, -2047, 2047); return int(4096.0 / (1.0 + std::exp(-d / 256.0))); }
inline uint32_t hmix(uint32_t a, uint32_t b) {
    uint32_t h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA77u;
    h ^= h >> 15; h *= 0xC2B2AE3Du; return h ^ (h >> 13);
}

struct Model {
    static constexpr int NC = 7, NS = 1024;
    int TB;   // bits per context table, scaled with the input (10..22)
    std::vector<uint16_t> pr;
    std::vector<uint8_t> cnt;
    std::vector<int> w = std::vector<int>(size_t(NS) * (NC + 1), 65536 / 3);
    std::vector<uint16_t> apm;
    const int* str = stretch_table();
    uint32_t idx[NC];
    int st[NC + 1], ns = 0, pm = 2048, ai = 0, awt = 0;
    int sq_cache[4096];
    explicit Model(int tb) : TB(tb), pr(size_t(NC) << tb, 32768), cnt(size_t(NC) << tb, 0) {
        apm.resize(size_t(1024) * 33);
        for (int c = 0; c < 1024; ++c) for (int j = 0; j < 33; ++j) apm[size_t(c) * 33 + size_t(j)] = uint16_t(squash((j - 16) * 128) * 16);
        for (int d = 0; d < 4096; ++d) sq_cache[d] = squash(d - 2048);
    }
    int p(const uint32_t* h, int set, int actx) {
        ns = set % NS;
        long long dot = 0;
        const int* ww = &w[size_t(ns) * (NC + 1)];
        for (int i = 0; i < NC; ++i) {
            idx[i] = (uint32_t(i) << TB) | (h[i] >> (32 - TB));
            st[i] = str[pr[idx[i]] >> 4];
            dot += (long long)st[i] * ww[i];
        }
        st[NC] = 256;
        dot += 256LL * ww[NC];
        pm = std::clamp(sq_cache[std::clamp(int(dot >> 16), -2047, 2047) + 2048], 1, 4095);
        const int s = str[pm] + 2048;
        awt = s & 127;
        ai = (actx & 1023) * 33 + (s >> 7);
        const int pa = (apm[size_t(ai)] * (128 - awt) + apm[size_t(ai) + 1] * awt) >> 11;
        return std::clamp((pm + 3 * pa) >> 2, 1, 4095);
    }
    void update(int bit) {
        const int err = ((bit << 12) - pm) * 6;
        int* ww = &w[size_t(ns) * (NC + 1)];
        for (int i = 0; i <= NC; ++i) ww[i] += (st[i] * err + 0x8000) >> 16;
        const int target = bit ? 65535 : 0;
        for (int i = 0; i < NC; ++i) {
            uint8_t& n = cnt[idx[i]];
            uint16_t& q = pr[idx[i]];
            q = uint16_t(int(q) + (target - int(q)) / (int(n) + 2));
            if (n < 60) ++n;
        }
        uint16_t& a0 = apm[size_t(ai)];
        uint16_t& a1 = apm[size_t(ai) + 1];
        a0 = uint16_t(int(a0) + ((target - int(a0)) * (128 - awt) >> 13));
        a1 = uint16_t(int(a1) + ((target - int(a1)) * awt >> 13));
    }
};

// mode 1: encode, 2: decode
struct Coder {
    int mode = 1;
    uint32_t x1 = 0, x2 = 0xFFFFFFFFu, x = 0;
    std::vector<uint8_t> out;
    std::span<const uint8_t> in;
    size_t ip = 0;
    uint32_t next() { return ip < in.size() ? in[ip++] : 0; }
    void start_decode(std::span<const uint8_t> b) { in = b; ip = 0; mode = 2; for (int i = 0; i < 4; ++i) x = (x << 8) | next(); }
    int code(int bit, int p) {
        const uint32_t xmid = x1 + uint32_t((uint64_t(x2 - x1) * uint32_t(p)) >> 12);
        if (mode == 2) bit = x <= xmid;
        if (bit) x2 = xmid; else x1 = xmid + 1;
        while (((x1 ^ x2) & 0xFF000000u) == 0) {
            if (mode == 1) out.push_back(uint8_t(x2 >> 24));
            x1 <<= 8; x2 = (x2 << 8) | 255;
            if (mode == 2) x = (x << 8) | next();
        }
        return bit;
    }
    void flush() { for (int i = 0; i < 4; ++i) { out.push_back(uint8_t(x1 >> 24)); x1 <<= 8; } }
};

inline int bucket(uint32_t r) { return r < 4 ? int(r) : r < 8 ? 4 : r < 16 ? 5 : r < 32 ? 6 : 7; }
inline int zbucket(uint32_t z) { return z < 4 ? int(z) : z < 8 ? 4 : z < 16 ? 5 : z < 64 ? 6 : 7; }

// Codes n ranks (encode: d holds them; decode: fills d).
inline void code_ranks(std::vector<uint8_t>& d, size_t n, Coder& C) {
    int tb = 10;
    while (tb < 22 && (size_t(1) << tb) < n * 2) ++tb;
    auto M = std::make_unique<Model>(tb);
    uint32_t p1 = 0, p2 = 0, p3 = 0, zr = 0, lnz = 0;
    if (C.mode == 2) d.assign(n, 0);
    uint32_t h[Model::NC];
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
