#pragma once
// Adaptive arithmetic coding of the IGDC fix-up lists (archive flag 16).
//
// After the block-swap phase, the fix-up lists mark the 1-bits left in the
// zero zone and the 0-bits left in the one zone. Instead of listing their
// positions, this coder walks every position p of the (swapped) bit vector in
// order and codes one symbol, "is p misplaced?", with a binary arithmetic coder.
// Each symbol is predicted from a context of bits already known to the decoder:
//   * which zone p is in,
//   * the 3 previous bits,
//   * if a row length is given (images: width in bits), the 3 bits above and
//     the bit two rows above,
//   * if side information is given, that value (0..15). Images and video pass
//     a 0..3 summary of the higher bit planes of the same sample; video adds
//     4 x a 0..3 class of the previous frame's error at that sample.
// Two predictions (a small and a large context) are mixed in the logistic
// domain by an online-trained mixer, and the decoder repeats every step, so
// the coding is exact.
#include <bit>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace igdc::fixup {

inline int squash(int d) {  // 1/(1+e^-d/256), returns 0..4095
    if (d > 2047) return 4095;
    if (d < -2047) return 0;
    static int t[4096];
    static bool init = false;
    if (!init) {
        for (int i = 0; i < 4096; ++i) t[i] = int(4096.0 / (1.0 + std::exp(-(i - 2048) / 256.0)));
        init = true;
    }
    return t[d + 2048];
}
inline int stretch(int p) {  // inverse of squash
    static int t[4096];
    static bool init = false;
    if (!init) {
        int pi = 0;
        for (int x = -2047; x <= 2047; ++x) {
            int v = squash(x);
            for (int j = pi; j <= v; ++j) t[j] = x;
            pi = v + 1;
        }
        for (int j = pi; j < 4096; ++j) t[j] = 2047;
        init = true;
    }
    return t[p];
}

struct Counter {
    uint16_t p = 32768;  // P(1) in 1/65536
    uint8_t n = 0;
    int p12() const { return std::max(1, std::min(4095, int(p >> 4))); }
    void update(int bit) {
        const int target = bit ? 65535 : 0;
        p = uint16_t(int(p) + (target - int(p)) / (int(n) + 2));
        if (n < 60) ++n;
    }
};

class Model {
public:
    // the large table grows with the input: 2^10 .. 2^20 entries
    Model(uint32_t row, bool use_side, uint64_t L)
        : row_(row), side_(use_side), lbits_(L <= 1024 ? 10 : std::min<uint32_t>(20, uint32_t(std::bit_width(L - 1)))),
          small_(1u << 14), large_(1u << lbits_) {}

    // ctx bits come from already-coded bits of the vector `b`
    void set_context(const std::vector<uint64_t>& b, uint64_t p, bool zero_zone, uint8_t side) {
        auto bit = [&](uint64_t q) -> uint32_t { return uint32_t((b[q >> 6] >> (q & 63)) & 1); };
        uint32_t w = p >= 1 ? bit(p - 1) : 0, ww = p >= 2 ? bit(p - 2) : 0, www = p >= 3 ? bit(p - 3) : 0;
        uint32_t n = 0, nw = 0, ne = 0, nn = 0, nww = 0, nee = 0;
        const bool rows = row_ >= 3;
        if (rows && p >= row_) {
            n = bit(p - row_);
            ne = bit(p - row_ + 1);
            nee = bit(p - row_ + 2);
            if (p >= row_ + 1) nw = bit(p - row_ - 1);
            if (p >= row_ + 2) nww = bit(p - row_ - 2);
            if (p >= 2 * uint64_t(row_)) nn = bit(p - 2 * uint64_t(row_));
        }
        const uint32_t s = side_ ? side : 0;
        const uint32_t z = zero_zone ? 1 : 0;
        c1_ = ((s >> 2) << 12) | (z << 11) | ((s & 3) << 9) | (w << 8) | (ww << 7) | (n << 6) | (nw << 5) | (ne << 4) | (nn << 3);
        c2_ = ((s >> 2) << 20) | (z << 19) | ((s & 3) << 17) | (w << 16) | (ww << 15) | (www << 14) | (n << 13) | (nw << 12) | (ne << 11) |
              (nn << 10) | (nww << 9) | (nee << 8) | (uint32_t(p >= 4 ? bit(p - 4) : 0) << 7) |
              (uint32_t(rows && p >= 2 * uint64_t(row_) + 1 ? bit(p - 2 * uint64_t(row_) - 1) : 0) << 6) |
              (uint32_t(rows && p >= 2 * uint64_t(row_) ? bit(p - 2 * uint64_t(row_) + 1) : 0) << 5);
        c1_ &= (1u << 14) - 1;
        c2_ = (c2_ ^ (c2_ >> lbits_)) & ((1u << lbits_) - 1);
        st_[0] = stretch(small_[c1_].p12());
        st_[1] = stretch(large_[c2_].p12());
        st_[2] = 256;  // bias
        const uint32_t ms = (c1_ & 0x3FF);
        int64_t dot = 0;
        for (int i = 0; i < 3; ++i) dot += int64_t(st_[i]) * mix_[ms][i];
        pr_ = std::max(1, std::min(4095, squash(int(dot >> 16))));
        ms_ = ms;
    }
    int p() const { return pr_; }  // P(symbol == 1) in 1/4096
    void update(int sym) {
        const int err = ((sym << 12) - pr_) * 7;
        for (int i = 0; i < 3; ++i) mix_[ms_][i] += (st_[i] * err + 0x8000) >> 16;
        small_[c1_].update(sym);
        large_[c2_].update(sym);
    }

private:
    uint32_t row_;
    bool side_;
    uint32_t lbits_;
    std::vector<Counter> small_, large_;
    uint32_t c1_ = 0, c2_ = 0, ms_ = 0;
    int st_[3] = {0, 0, 0};
    int pr_ = 2048;
    struct W { int v[3] = {1 << 15, 1 << 15, 0}; int& operator[](int i) { return v[i]; } };
    std::vector<W> mix_ = std::vector<W>(1024);
};

class Encoder {
public:
    std::vector<uint8_t> out;
    void encode(int bit, int p12) {
        const uint32_t xmid = x1 + uint32_t((uint64_t(x2 - x1) * uint32_t(p12)) >> 12);
        if (bit) x2 = xmid; else x1 = xmid + 1;
        while (((x1 ^ x2) & 0xFF000000u) == 0) {
            out.push_back(uint8_t(x2 >> 24));
            x1 <<= 8;
            x2 = (x2 << 8) | 255;
        }
    }
    void flush() { for (int i = 0; i < 4; ++i) { out.push_back(uint8_t(x1 >> 24)); x1 <<= 8; } }
private:
    uint32_t x1 = 0, x2 = 0xFFFFFFFFu;
};

class Decoder {
public:
    explicit Decoder(std::span<const uint8_t> in) : in_(in) {
        for (int i = 0; i < 4; ++i) x = (x << 8) | next();
    }
    int decode(int p12) {
        const uint32_t xmid = x1 + uint32_t((uint64_t(x2 - x1) * uint32_t(p12)) >> 12);
        const int bit = x <= xmid;
        if (bit) x2 = xmid; else x1 = xmid + 1;
        while (((x1 ^ x2) & 0xFF000000u) == 0) {
            x1 <<= 8;
            x2 = (x2 << 8) | 255;
            x = (x << 8) | next();
        }
        return bit;
    }
private:
    uint32_t next() { return pos_ < in_.size() ? in_[pos_++] : 0; }
    std::span<const uint8_t> in_;
    size_t pos_ = 0;
    uint32_t x1 = 0, x2 = 0xFFFFFFFFu, x = 0;
};

inline uint8_t side_at(std::span<const uint8_t> side, uint64_t p) { return p < side.size() ? side[p] & 15 : 0; }

// words: the bit vector after the swap phase, L bits; positions below zero_count form the zero zone
inline std::vector<uint8_t> encode(const std::vector<uint64_t>& words, uint64_t L, uint64_t zero_count,
                                   uint32_t row, std::span<const uint8_t> side) {
    Model m(row, !side.empty(), L);
    Encoder e;
    for (uint64_t p = 0; p < L; ++p) {
        const bool zz = p < zero_count;
        m.set_context(words, p, zz, side_at(side, p));
        const int bit = int((words[p >> 6] >> (p & 63)) & 1);
        const int sym = zz ? bit : !bit;  // misplaced?
        e.encode(sym, m.p());
        m.update(sym);
    }
    e.flush();
    return e.out;
}

inline void decode(std::span<const uint8_t> data, std::vector<uint64_t>& words, uint64_t L, uint64_t zero_count,
                   uint32_t row, std::span<const uint8_t> side) {
    Model m(row, !side.empty(), L);
    Decoder d(data);
    for (uint64_t p = 0; p < L; ++p) {
        const bool zz = p < zero_count;
        m.set_context(words, p, zz, side_at(side, p));
        const int sym = d.decode(m.p());
        m.update(sym);
        const uint64_t bit = zz ? uint64_t(sym) : uint64_t(!sym);
        words[p >> 6] = (words[p >> 6] & ~(1ULL << (p & 63))) | (bit << (p & 63));
    }
}

}  // namespace igdc::fixup
