#pragma once
// Context-model coder for mapped prediction errors of image and video planes
// (maximum-compression mode). Replaces the 8 IGDC bit planes per channel.
//
// A mapped residual v (zigzag: 0, -1, 1, -2, ...) is coded as its magnitude
// m = |e| and sign:
//   1. m == 0 ?
//   2. size class of m, unary: 1 | 2 | 3-4 | 5-8 | 9-16 | 17-32 | 33-64 | 65-128
//   3. the remaining bits of m inside its class, most significant first
//   4. the sign, when m > 0
// Each binary decision is predicted from hashed contexts of: the magnitudes
// of the already-coded neighbours (left, up, up-left, up-right, two left, two
// up), their total ("activity"), the previous frame's residuals at and around
// the same position (video), and the co-located residuals of a reference
// plane (G for R and B, luma for chroma); signs of the same neighbours for
// the sign. A mixer and an APM combine them; a binary arithmetic coder codes.
//
// A PlaneCoder keeps its statistics from one call to the next, so a video
// plane keeps learning from frame to frame. Each call writes one segment:
// uint32 length | arithmetic-coded bytes.
#include "cm_core.hpp"

#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace igdc::rcm {

struct Side {
    const std::vector<uint8_t>* prev = nullptr;   // previous frame's mapped residuals of this plane
    const std::vector<uint8_t>* ref = nullptr;    // mapped residuals of the reference plane
    uint32_t ref_w = 0, ref_h = 0;                // its size
    int ref_scale = 1;                            // ref is ref_scale times larger per dimension
    size_t zoff = 0;                              // volumes: when no ref, use the residual zoff samples
                                                  // back (the same voxel one slice down) in its place
};

namespace detail {
inline int mag(uint8_t v) { return (int(v) + 1) >> 1; }
inline int sgn(uint8_t v) { return v == 0 ? 0 : (v & 1) ? 2 : 1; }   // 0 none, 1 +, 2 -
inline int q8(int m) { return m == 0 ? 0 : m == 1 ? 1 : m == 2 ? 2 : m <= 4 ? 3 : m <= 8 ? 4 : m <= 16 ? 5 : m <= 32 ? 6 : 7; }
inline int q16(int a) {
    int k = 0;
    while (a > 0 && k < 15) { a >>= 1; ++k; }   // 0, 1, 2-3, 4-7, ...
    return k;
}
inline int mclass(int m) { return m <= 2 ? m : m <= 4 ? 3 : m <= 8 ? 4 : m <= 16 ? 5 : m <= 32 ? 6 : m <= 64 ? 7 : 8; }
inline int class_lo(int k) { return k <= 2 ? k : (1 << (k - 2)) + 1; }
inline int class_bits(int k) { return k <= 2 ? 0 : k - 2; }
template <class T> void put(std::vector<uint8_t>& o, T v) { for (size_t b = 0; b < sizeof(T); ++b) o.push_back(uint8_t(uint64_t(v) >> (8 * b))); }
template <class T> T take(std::span<const uint8_t> a, size_t& at) {
    if (at + sizeof(T) > a.size()) throw std::runtime_error("IGDC residual coder: truncated");
    uint64_t v = 0;
    for (size_t b = 0; b < sizeof(T); ++b) v |= uint64_t(a[at + b]) << (8 * b);
    at += sizeof(T);
    return T(v);
}
}  // namespace detail

class PlaneCoder {
public:
    static constexpr int NC = 8;
    explicit PlaneCoder(size_t samples_hint) : M_(std::make_unique<cm::Model<NC>>(cm::table_bits_for(samples_hint * 2))) {}

    std::vector<uint8_t> encode(const std::vector<uint8_t>& r, uint32_t w, uint32_t h, const Side& s) {
        cm::Coder C;
        std::vector<uint8_t> work = r;
        run(work, w, h, s, C);
        C.flush();
        std::vector<uint8_t> out;
        detail::put<uint32_t>(out, uint32_t(C.out.size()));
        out.insert(out.end(), C.out.begin(), C.out.end());
        return out;
    }
    std::vector<uint8_t> decode(std::span<const uint8_t> in, size_t& cur, uint32_t w, uint32_t h, const Side& s) {
        const uint32_t len = detail::take<uint32_t>(in, cur);
        if (len > in.size() - cur) throw std::runtime_error("IGDC residual coder: truncated segment");
        cm::Coder C;
        C.start_decode(in.subspan(cur, len));
        cur += len;
        std::vector<uint8_t> r(size_t(w) * h, 0);
        run(r, w, h, s, C);
        return r;
    }

private:
    std::unique_ptr<cm::Model<NC>> M_;

    // Codes (mode 1) or decodes (mode 2) r in raster order.
    void run(std::vector<uint8_t>& r, uint32_t w, uint32_t h, const Side& s, cm::Coder& C) {
        using namespace detail;
        auto& M = *M_;
        uint32_t hh[NC];
        for (uint32_t y = 0; y < h; ++y) {
            for (uint32_t x = 0; x < w; ++x) {
                const size_t i = size_t(y) * w + x;
                auto at = [&](int dx, int dy) -> uint8_t {
                    const int xx = int(x) + dx, yy = int(y) + dy;
                    if (xx < 0 || yy < 0 || xx >= int(w)) return 0;
                    return r[size_t(yy) * w + size_t(xx)];
                };
                const uint8_t vA = at(-1, 0), vB = at(0, -1), vC = at(-1, -1), vD = at(1, -1), vAA = at(-2, 0), vBB = at(0, -2);
                const int A = mag(vA), B = mag(vB), Cm = mag(vC), D = mag(vD), AA = mag(vAA), BB = mag(vBB);
                const int act = q16(2 * (A + B) + Cm + D + AA + BB);
                const int qA = q8(A), qB = q8(B), qC = q8(Cm), qD = q8(D);
                int P = 0, Pn = 0, sP = 0;
                if (s.prev) {
                    const auto& pv = *s.prev;
                    P = mag(pv[i]);
                    sP = sgn(pv[i]);
                    int sum = 0;
                    if (x > 0) sum += mag(pv[i - 1]);
                    if (x + 1 < w) sum += mag(pv[i + 1]);
                    if (y > 0) sum += mag(pv[i - w]);
                    if (y + 1 < h) sum += mag(pv[i + w]);
                    Pn = q16(sum);
                }
                int R = 0, sR = 0;
                if (s.ref) {
                    const auto& rv = *s.ref;
                    const uint32_t rx = x * uint32_t(s.ref_scale), ry = y * uint32_t(s.ref_scale);
                    if (rx < s.ref_w && ry < s.ref_h) {
                        const size_t j = size_t(ry) * s.ref_w + rx;
                        int sum = 0;
                        for (int dy = 0; dy < s.ref_scale; ++dy)
                            for (int dx = 0; dx < s.ref_scale; ++dx)
                                if (rx + uint32_t(dx) < s.ref_w && ry + uint32_t(dy) < s.ref_h) sum += mag(rv[j + size_t(dy) * s.ref_w + size_t(dx)]);
                        R = sum;
                        sR = sgn(rv[j]);
                    }
                }
                if (!s.ref && s.zoff && i >= s.zoff) { R = mag(r[i - s.zoff]); sR = sgn(r[i - s.zoff]); }
                const int qP = q8(P), qR = q8(R);
                const uint32_t base1 = uint32_t(qA | qB << 3);
                // one binary decision; node: small id for the decision, tag: extra (mantissa prefix)
                auto bit = [&](int node, uint32_t tag, int b) {
                    const uint32_t nt = uint32_t(node) << 16 | tag;
                    hh[0] = cm::hmix(nt, base1);
                    hh[1] = cm::hmix(nt, 0x100u | uint32_t(act));
                    hh[2] = cm::hmix(nt, 0x10000u | uint32_t(qA | qB << 3 | qC << 6 | qD << 9));
                    hh[3] = cm::hmix(nt, 0x200000u | uint32_t(act | qP << 4 | Pn << 7));
                    hh[4] = cm::hmix(nt, 0x400000u | uint32_t(act | qR << 4));
                    hh[5] = cm::hmix(nt, 0x800000u | uint32_t(std::min(A, 15) | std::min(B, 15) << 4));
                    hh[6] = cm::hmix(nt, 0x1000000u | uint32_t(qA | q8(AA) << 3 | qB << 6 | q8(BB) << 9));
                    hh[7] = cm::hmix(nt, 0x2000000u | uint32_t(qP | qR << 3 | qA << 6 | (s.prev ? 512 : 0) | (s.ref || s.zoff ? 1024 : 0)));
                    const int pr = M.p(hh, node * 32 + act, node * 32 + std::min(qA + qB + qP, 31));
                    b = C.code(b, pr);
                    M.update(b);
                    return b;
                };
                auto sbit = [&](int b) {   // sign, with sign contexts
                    const uint32_t nt = uint32_t(30) << 16;
                    const int sA = sgn(vA), sB = sgn(vB), sC = sgn(vC), sD = sgn(vD);
                    hh[0] = cm::hmix(nt, uint32_t(sA | sB << 2));
                    hh[1] = cm::hmix(nt, 0x100u | uint32_t(sA | sB << 2 | sC << 4 | sD << 6));
                    hh[2] = cm::hmix(nt, 0x10000u | uint32_t(sP | sA << 2 | qP << 4));
                    hh[3] = cm::hmix(nt, 0x200000u | uint32_t(sR | sA << 2 | qR << 4));
                    hh[4] = cm::hmix(nt, 0x400000u | uint32_t(sA | sB << 2 | sP << 4 | sR << 6));
                    hh[5] = cm::hmix(nt, 0x800000u | uint32_t(sA | sgn(vAA) << 2 | sB << 4 | sgn(vBB) << 6));
                    hh[6] = cm::hmix(nt, 0x1000000u | uint32_t(act));
                    hh[7] = cm::hmix(nt, 0x2000000u | uint32_t(sA | sB << 2 | sC << 4 | sD << 6 | sP << 8 | sR << 10));
                    const int pr = M.p(hh, 30 * 32 + act, 30 * 32 + (sA | sB << 2));
                    b = C.code(b, pr);
                    M.update(b);
                    return b;
                };

                const uint8_t v = C.mode == 2 ? 0 : r[i];
                int m = mag(v);
                if (bit(1, 0, m == 0)) { m = 0; }
                else {
                    const int kc = C.mode == 2 ? 0 : mclass(m);
                    int k = 1;
                    while (k < 8 && !bit(1 + k, 0, kc == k)) ++k;   // nodes 2..8
                    const int nb = class_bits(k);
                    int off = 0;
                    const int target = m - class_lo(k);
                    for (int j = nb - 1; j >= 0; --j) {
                        const int b = bit(10 + k, uint32_t(1 << (nb - 1 - j) | off), C.mode == 2 ? 0 : (target >> j) & 1);
                        off = off << 1 | b;
                    }
                    m = class_lo(k) + off;
                }
                int neg = 0;
                if (m > 0) neg = sbit(C.mode == 2 ? 0 : int(v & 1));
                if (C.mode == 2) r[i] = uint8_t(m == 0 ? 0 : neg ? 2 * m - 1 : 2 * m);
            }
        }
    }
};

}  // namespace igdc::rcm
