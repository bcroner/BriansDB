#pragma once
// Shared context-mixing core: hashed adaptive probabilities, a gated linear
// mixer, an APM and a 32-bit binary arithmetic coder. Used by the text
// (text_cm.hpp) and image/video (residual_cm.hpp) context-model coders.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace igdc::cm {

inline int squash(int d) { d = std::clamp(d, -2047, 2047); return int(4096.0 / (1.0 + std::exp(-d / 256.0))); }

inline const int* stretch_table() {
    static int t[4096];
    static bool init = false;
    if (!init) {
        int pi = 0;
        for (int x = -2047; x <= 2047; ++x) {
            const int v = squash(x);
            for (int j = pi; j <= v && j < 4096; ++j) t[j] = x;
            pi = v + 1;
        }
        for (int j = pi; j < 4096; ++j) t[j] = 2047;
        init = true;
    }
    return t;
}

inline uint32_t hmix(uint32_t a, uint32_t b) {
    uint32_t h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA77u;
    h ^= h >> 15; h *= 0xC2B2AE3Du; return h ^ (h >> 13);
}

// NC hashed contexts of 2^TB slots each; NS mixer weight sets; 1024 APM contexts.
template <int NC>
struct Model {
    static constexpr int NS = 1024;
    int TB;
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
    // P(bit = 1), 12 bits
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
    size_t ip = 0, over = 0;
    // The encoder writes exactly the bytes a decoder consumes; the margin only
    // stops a damaged length field from decoding padding without end.
    uint32_t next() {
        if (ip < in.size()) return in[ip++];
        if (++over > 64) throw std::runtime_error("Invalid IGDC archive: coded data ends early");
        return 0;
    }
    void start_decode(std::span<const uint8_t> b) { in = b; ip = 0; over = 0; mode = 2; x1 = 0; x2 = 0xFFFFFFFFu; x = 0; for (int i = 0; i < 4; ++i) x = (x << 8) | next(); }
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

inline int table_bits_for(size_t n, int max_bits = 22) {
    int tb = 10;
    while (tb < max_bits && (size_t(1) << tb) < n * 2) ++tb;
    return tb;
}

}  // namespace igdc::cm
