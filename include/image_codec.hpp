#pragma once
// IGDC image mode (StreamType::Image): lossless 8-bit grayscale or RGB images
// given as binary PGM (P5) or PPM (P6) files.
//
//   1. Colour decorrelation (RGB only, reversible): G, R-G, B-G (mod 256).
//   2. Each pixel is predicted from its left (a), upper (b) and upper-left (c)
//      neighbours with the median edge detector (LOCO-I / JPEG-LS):
//        c >= max(a,b): min(a,b);  c <= min(a,b): max(a,b);  else a + b - c.
//   3. The prediction error e = x - pred (mod 256, read as -128..127) is mapped
//      to 2e for e >= 0 and -2e-1 for e < 0, so small errors become small numbers
//      whose high bits are almost all 0.
//   4. For every channel, the mapped errors are split into 8 bit planes and each
//      plane is sorted by the IGDC core on its own, because each plane has its
//      own balance of 0s and 1s. Each plane is given the image width and the
//      higher planes of the same pixels as context for the fix-up coder.
//
// Archive: ArchiveHeader(type Image) | flags (0 = MED prediction, 1 = stored,
//          2 = blended prediction, 3 = chosen per channel: a predictor byte,
//          0 MED or 1 blended, precedes each channel's planes; 4 = RGB with a
//          configuration byte per channel; 5 and 6 = as 4 and 3, with each
//          channel's residuals coded by the context model of residual_cm.hpp
//          (maximum-compression mode) instead of 8 IGDC bit planes)
//          | uint32 header_len | PNM header bytes | uint32 width | uint32 height
//          | uint8 channels | per channel, per plane (MSB first): uint32 len + IGDC archive
#include "igdc.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "residual_cm.hpp"

namespace igdc::image {

struct PnmInfo {
    bool ok = false;
    size_t header_len = 0;
    uint32_t width = 0, height = 0;
    uint8_t channels = 0;
};

inline PnmInfo parse_pnm(std::span<const uint8_t> in) {
    PnmInfo info;
    if (in.size() < 3 || in[0] != 'P' || (in[1] != '5' && in[1] != '6')) return info;
    size_t p = 2;
    uint64_t vals[3] = {0, 0, 0};
    for (int v = 0; v < 3; ++v) {
        while (p < in.size()) {
            if (in[p] == '#') { while (p < in.size() && in[p] != '\n') ++p; }
            else if (std::isspace(in[p])) ++p;
            else break;
        }
        if (p >= in.size() || !std::isdigit(in[p])) return info;
        while (p < in.size() && std::isdigit(in[p]) && vals[v] < 100000000) vals[v] = vals[v] * 10 + (in[p++] - '0');
    }
    if (p >= in.size() || !std::isspace(in[p])) return info;
    ++p;  // exactly one whitespace byte before the raster
    info.channels = in[1] == '5' ? 1 : 3;
    info.width = static_cast<uint32_t>(vals[0]);
    info.height = static_cast<uint32_t>(vals[1]);
    if (vals[2] != 255 || info.width == 0 || info.height == 0) return info;
    if (in.size() - p != static_cast<uint64_t>(info.width) * info.height * info.channels) return info;
    info.header_len = p;
    info.ok = true;
    return info;
}

inline uint8_t med(uint8_t a, uint8_t b, uint8_t c) {
    const uint8_t mx = a > b ? a : b, mn = a > b ? b : a;
    if (c >= mx) return mn;
    if (c <= mn) return mx;
    return static_cast<uint8_t>(a + b - c);
}

inline uint8_t zigzag(uint8_t d) {
    const int e = static_cast<int8_t>(d);
    return static_cast<uint8_t>(e >= 0 ? 2 * e : -2 * e - 1);
}
inline uint8_t unzigzag(uint8_t z) {
    return static_cast<uint8_t>((z & 1) ? -static_cast<int>((z + 1) >> 1) : (z >> 1));
}

// residuals for one channel plane (w*h samples)
inline std::vector<uint8_t> predict(const std::vector<uint8_t>& ch, uint32_t w, uint32_t h) {
    std::vector<uint8_t> r(ch.size());
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            const size_t i = size_t(y) * w + x;
            const uint8_t a = x ? ch[i - 1] : (y ? ch[i - w] : 0);
            const uint8_t b = y ? ch[i - w] : a;
            const uint8_t c = (x && y) ? ch[i - w - 1] : b;
            r[i] = zigzag(static_cast<uint8_t>(ch[i] - med(a, b, c)));
        }
    return r;
}

inline std::vector<uint8_t> unpredict(const std::vector<uint8_t>& r, uint32_t w, uint32_t h) {
    std::vector<uint8_t> ch(r.size());
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            const size_t i = size_t(y) * w + x;
            const uint8_t a = x ? ch[i - 1] : (y ? ch[i - w] : 0);
            const uint8_t b = y ? ch[i - w] : a;
            const uint8_t c = (x && y) ? ch[i - w - 1] : b;
            ch[i] = static_cast<uint8_t>(unzigzag(r[i]) + med(a, b, c));
        }
    return ch;
}

// Blended prediction (archive flag 2). Each pixel is predicted by NP simple
// rules; each rule's vote is weighted by the inverse of its recent error on the
// already-decoded neighbours (left, up, up-left, up-right). Integer arithmetic
// only, so encoder and decoder agree on every platform.
constexpr int NP = 11;

struct Blender {
    uint32_t w, h;
    std::vector<uint16_t> err;  // NP errors per pixel
    Blender(uint32_t w_, uint32_t h_) : w(w_), h(h_), err(size_t(w_) * h_ * NP, 0) {}

    static void rules(int W, int N, int NW, int NE, int WW, int NN, int out[NP]) {
        out[0] = W;
        out[1] = N;
        out[2] = NE;
        out[3] = NW;
        out[4] = W + N - NW;           // plane through the three neighbours
        out[5] = (W + N + 1) >> 1;
        out[6] = (W + NE + 1) >> 1;
        out[7] = W + NE - N;
        out[8] = 2 * W - WW;           // continue the horizontal slope
        out[9] = 2 * N - NN;           // continue the vertical slope
        out[10] = med(uint8_t(W), uint8_t(N), uint8_t(NW));
        for (int i = 0; i < NP; ++i) out[i] = out[i] < 0 ? 0 : out[i] > 255 ? 255 : out[i];
    }

    // returns the prediction for pixel (x,y); fills p[] with each rule's value
    uint8_t predict(const std::vector<uint8_t>& ch, uint32_t x, uint32_t y, int p[NP]) const {
        auto at = [&](int xx, int yy) -> int {  // yy >= 0; xx clamped to the row
            if (xx < 0) xx = 0;
            if (xx >= int(w)) xx = int(w) - 1;
            return ch[size_t(yy) * w + uint32_t(xx)];
        };
        const int X = int(x), Y = int(y);
        int W = x ? at(X - 1, Y) : (y ? at(X, Y - 1) : 0);
        int N = y ? at(X, Y - 1) : W;
        int NW = (x && y) ? at(X - 1, Y - 1) : N;
        int NE = y ? at(X + 1, Y - 1) : N;
        int WW = x > 1 ? at(X - 2, Y) : W;
        int NN = y > 1 ? at(X, Y - 2) : N;
        rules(W, N, NW, NE, WW, NN, p);
        if (!y || !x) return uint8_t(p[x ? 0 : 1]);
        uint64_t num = 0, den = 0;
        const size_t iW = (size_t(y) * w + x - 1) * NP, iN = (size_t(y - 1) * w + x) * NP,
                     iNW = (size_t(y - 1) * w + x - 1) * NP,
                     iNE = (size_t(y - 1) * w + (x + 1 < w ? x + 1 : x)) * NP;
        for (int i = 0; i < NP; ++i) {
            const uint32_t e = 2u * err[iW + i] + 2u * err[iN + i] + err[iNW + i] + err[iNE + i];
            const uint64_t wt = (1ull << 24) / (uint64_t(e) * e + 1);
            num += wt * uint64_t(p[i]);
            den += wt;
        }
        return uint8_t((num + den / 2) / den);
    }

    void update(uint32_t x, uint32_t y, const int p[NP], uint8_t actual) {
        const size_t i0 = (size_t(y) * w + x) * NP;
        for (int i = 0; i < NP; ++i) err[i0 + i] = uint16_t(p[i] > actual ? p[i] - actual : actual - p[i]);
    }
};

inline std::vector<uint8_t> predict_blend(const std::vector<uint8_t>& ch, uint32_t w, uint32_t h) {
    std::vector<uint8_t> r(ch.size());
    Blender b(w, h);
    int p[NP];
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            const size_t i = size_t(y) * w + x;
            r[i] = zigzag(static_cast<uint8_t>(ch[i] - b.predict(ch, x, y, p)));
            b.update(x, y, p, ch[i]);
        }
    return r;
}

inline std::vector<uint8_t> unpredict_blend(const std::vector<uint8_t>& r, uint32_t w, uint32_t h) {
    std::vector<uint8_t> ch(r.size());
    Blender b(w, h);
    int p[NP];
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            const size_t i = size_t(y) * w + x;
            ch[i] = static_cast<uint8_t>(unzigzag(r[i]) + b.predict(ch, x, y, p));
            b.update(x, y, p, ch[i]);
        }
    return ch;
}

// Rejects headers whose sample count overflows or exceeds 2^36, or that claim
// more frames than the stream has bytes (every coded frame takes at least one).
inline void check_dims(std::initializer_list<uint32_t> dims, uint32_t frames, size_t stream_bytes, const char* what) {
    uint64_t n = 1;
    bool ok = frames <= stream_bytes;
    for (uint32_t d : dims) {
        if (d == 0) { ok = ok && frames == 0; break; }
        if (n > (1ull << 36) / d) { ok = false; break; }
        n *= d;
    }
    if (!ok || (frames && n > (1ull << 36) / frames)) throw std::runtime_error(std::string(what) + ": bad header");
}

template <typename T>
inline void put(std::vector<uint8_t>& o, T v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    o.insert(o.end(), p, p + sizeof(T));
}
template <typename T>
inline T take(std::span<const uint8_t> in, size_t& cur) {
    if (in.size() - cur < sizeof(T) || cur > in.size()) throw std::runtime_error("Invalid IGDC image archive: truncated");
    T v;
    std::memcpy(&v, in.data() + cur, sizeof(T));
    cur += sizeof(T);
    return v;
}

// ---------------- cross-channel prediction (archive flag 4) ----------------
// Channel order G, R, B. Each channel has a config byte:
//   bit 0      base predictor: 0 MED, 1 blended
//   bit 1      0: code the channel minus G (R-G, B-G) with no correction
//              1: code the channel itself; its prediction gets a correction
//                 k/4 * (the reference channel's prediction error at this pixel)
//   bits 2-4   k - 1 (k = 1..8, i.e. 0.25 .. 2.0)
//   bits 5-6   reference: 0 G, 1 R, 2 average of G and R
// G always uses bit 1 = 0 and no correction.
struct ChannelConfig {
    uint8_t base = 0, cross = 0, k = 4, ref = 0;
    uint8_t byte() const { return uint8_t(base | (cross << 1) | ((k - 1) << 2) | (ref << 5)); }
    static ChannelConfig from(uint8_t b) {
        ChannelConfig c;
        c.base = b & 1; c.cross = (b >> 1) & 1; c.k = uint8_t(((b >> 2) & 7) + 1); c.ref = (b >> 5) & 3;
        return c;
    }
};

// Sequential predictor for one channel; encode and decode share it.
struct SeqPredictor {
    uint32_t w, h;
    uint8_t base;
    Blender bl;
    int p[NP];
    SeqPredictor(uint32_t w_, uint32_t h_, uint8_t base_) : w(w_), h(h_), base(base_), bl(base_ ? w_ : 1, base_ ? h_ : 1) {}
    uint8_t at(const std::vector<uint8_t>& ch, uint32_t x, uint32_t y) {
        if (base) return bl.predict(ch, x, y, p);
        const size_t i = size_t(y) * w + x;
        const uint8_t a = x ? ch[i - 1] : (y ? ch[i - w] : 0);
        const uint8_t b = y ? ch[i - w] : a;
        const uint8_t c = (x && y) ? ch[i - w - 1] : b;
        return med(a, b, c);
    }
    void done(uint32_t x, uint32_t y, uint8_t actual) { if (base) bl.update(x, y, p, actual); }
};

inline int cross_term(const ChannelConfig& c, const std::vector<int16_t>* refs[2], size_t i) {
    if (!c.cross) return 0;
    int s = c.ref == 0 ? refs[0][0][i] : c.ref == 1 ? refs[1][0][i] : (refs[0][0][i] + refs[1][0][i]) / 2;
    const int t = c.k * s;
    return t >= 0 ? (t + 2) >> 2 : -((-t + 2) >> 2);
}

// v: the coded channel values (already R-G etc. when cross == 0). Returns the
// mapped residuals and the signed prediction errors (the reference signal).
inline std::vector<uint8_t> predict_cfg(const std::vector<uint8_t>& v, uint32_t w, uint32_t h, const ChannelConfig& c,
                                        const std::vector<int16_t>* refs[2], std::vector<int16_t>& err) {
    std::vector<uint8_t> r(v.size());
    err.assign(v.size(), 0);
    SeqPredictor sp(w, h, c.base);
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            const size_t i = size_t(y) * w + x;
            int pr = sp.at(v, x, y) + cross_term(c, refs, i);
            pr = pr < 0 ? 0 : pr > 255 ? 255 : pr;
            const uint8_t d = static_cast<uint8_t>(v[i] - pr);
            r[i] = zigzag(d);
            err[i] = static_cast<int8_t>(d);
            sp.done(x, y, v[i]);
        }
    return r;
}

inline std::vector<uint8_t> unpredict_cfg(const std::vector<uint8_t>& r, uint32_t w, uint32_t h, const ChannelConfig& c,
                                          const std::vector<int16_t>* refs[2], std::vector<int16_t>& err) {
    std::vector<uint8_t> v(r.size());
    err.assign(r.size(), 0);
    SeqPredictor sp(w, h, c.base);
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            const size_t i = size_t(y) * w + x;
            int pr = sp.at(v, x, y) + cross_term(c, refs, i);
            pr = pr < 0 ? 0 : pr > 255 ? 255 : pr;
            const uint8_t d = unzigzag(r[i]);
            v[i] = static_cast<uint8_t>(pr + d);
            err[i] = static_cast<int8_t>(d);
            sp.done(x, y, v[i]);
        }
    return v;
}

// Rough cost of a residual set: order-0 entropy of the mapped residuals, in bits.
inline double residual_cost(const std::vector<uint8_t>& r) {
    std::vector<uint32_t> f(256, 0);
    for (uint8_t b : r) ++f[b];
    double bits = 0;
    for (uint32_t c : f) if (c) bits -= double(c) * std::log2(double(c) / double(r.size()));
    return bits;
}

// The 8 bit planes of one channel's mapped residuals, each an IGDC archive
// preceded by its length.
// extra: optional per-sample context 0..3 known to the decoder (video: the
// previous frame's error class), combined into the coder's side information.
inline std::vector<uint8_t> encode_channel(const std::vector<uint8_t>& r, uint32_t w,
                                           const std::vector<uint8_t>* extra = nullptr) {
    const size_t n = r.size();
    std::vector<uint8_t> out, side(n);
    for (int bit = 7; bit >= 0; --bit) {
        std::vector<uint8_t> plane((n + 7) / 8, 0);
        for (size_t i = 0; i < n; ++i) {
            plane[i >> 3] |= static_cast<uint8_t>(((r[i] >> bit) & 1U) << (i & 7));
            side[i] = static_cast<uint8_t>(std::min(3, r[i] >> (bit + 1)) | (extra ? ((*extra)[i] & 3) << 2 : 0));
        }
        const std::vector<uint8_t> a = igdc::compress(plane, StreamType::GenericBinary, CodingHint{w, side});
        put<uint32_t>(out, static_cast<uint32_t>(a.size()));
        out.insert(out.end(), a.begin(), a.end());
    }
    return out;
}

inline std::vector<uint8_t> compress(std::span<const uint8_t> input, bool cm = false) {
    ArchiveHeader hdr{};
    hdr.type = StreamType::Image;
    hdr.original_size = input.size();
    std::vector<uint8_t> out;
    put(out, hdr);

    const PnmInfo info = parse_pnm(input);
    if (!info.ok) {  // not an 8-bit PGM/PPM: store
        out.push_back(1);
        out.insert(out.end(), input.begin(), input.end());
        return out;
    }
    const uint32_t w = info.width, h = info.height;
    const size_t n = size_t(w) * h;
    const uint8_t* px = input.data() + info.header_len;

    out.push_back(info.channels == 3 ? (cm ? 5 : 4) : (cm ? 6 : 3));  // 4/5: cross-channel configs; 3/6: predictor per channel
    put<uint32_t>(out, static_cast<uint32_t>(info.header_len));
    out.insert(out.end(), input.begin(), input.begin() + static_cast<std::ptrdiff_t>(info.header_len));
    put<uint32_t>(out, w);
    put<uint32_t>(out, h);
    out.push_back(info.channels);

    if (info.channels == 1) {
        std::vector<uint8_t> ch(px, px + n);
        std::vector<uint8_t> best;
        uint8_t best_pred = 0;
        for (uint8_t pred = 0; pred < 2; ++pred) {
            const std::vector<uint8_t> r = pred ? predict_blend(ch, w, h) : predict(ch, w, h);
            const std::vector<uint8_t> enc = cm ? rcm::PlaneCoder(n).encode(r, w, h, rcm::Side{}) : encode_channel(r, w);
            if (pred == 0 || enc.size() < best.size()) { best = enc; best_pred = pred; }
        }
        out.push_back(best_pred);
        out.insert(out.end(), best.begin(), best.end());
    } else {
        std::vector<uint8_t> orig[3];   // G, R, B
        for (int c = 0; c < 3; ++c) orig[c].resize(n);
        for (size_t i = 0; i < n; ++i) {
            orig[0][i] = px[3 * i + 1];
            orig[1][i] = px[3 * i + 0];
            orig[2][i] = px[3 * i + 2];
        }
        std::vector<int16_t> errs[3];
        std::vector<uint8_t> r0;   // channel 0's mapped residuals: context for the others (cm)
        for (int c = 0; c < 3; ++c) {
            std::vector<uint8_t> diff(n);
            for (size_t i = 0; i < n; ++i) diff[i] = static_cast<uint8_t>(orig[c][i] - orig[0][i]);
            const std::vector<int16_t>* refs[2] = {&errs[0], &errs[1]};
            // candidate configurations, ranked by a cheap cost estimate
            struct Cand { ChannelConfig cfg; double cost; };
            std::vector<Cand> cands;
            for (uint8_t base = 0; base < 2; ++base) {
                ChannelConfig cf; cf.base = base;
                cands.push_back({cf, 0});
                if (c == 0) continue;
                for (uint8_t k = 1; k <= 8; ++k)
                    for (uint8_t ref = 0; ref < (c == 2 ? 3 : 1); ++ref) {
                        ChannelConfig cc; cc.base = base; cc.cross = 1; cc.k = k; cc.ref = ref;
                        cands.push_back({cc, 0});
                    }
            }
            std::vector<int16_t> e;
            for (auto& cd : cands) cd.cost = residual_cost(predict_cfg(cd.cfg.cross || c == 0 ? orig[c] : diff, w, h, cd.cfg, refs, e));
            std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.cost < b.cost; });
            // full encoding for the 3 most promising
            std::vector<uint8_t> best;
            ChannelConfig best_cfg;
            std::vector<int16_t> best_err;
            std::vector<uint8_t> best_r;
            for (size_t j = 0; j < cands.size() && j < 3; ++j) {
                const ChannelConfig& cf = cands[j].cfg;
                const std::vector<uint8_t> r = predict_cfg(cf.cross || c == 0 ? orig[c] : diff, w, h, cf, refs, e);
                rcm::Side sd;
                if (c > 0) { sd.ref = &r0; sd.ref_w = w; sd.ref_h = h; }
                const std::vector<uint8_t> enc = cm ? rcm::PlaneCoder(n).encode(r, w, h, sd) : encode_channel(r, w);
                if (best.empty() || enc.size() < best.size()) { best = enc; best_cfg = cf; best_err = e; best_r = r; }
            }
            errs[c] = best_err;
            if (c == 0) r0 = best_r;
            out.push_back(best_cfg.byte());
            out.insert(out.end(), best.begin(), best.end());
        }
    }
    reinterpret_cast<ArchiveHeader*>(out.data())->compressed_size = out.size();
    if (out.size() > input.size() + sizeof(ArchiveHeader) + 1) {  // no gain: store
        out.resize(sizeof(ArchiveHeader));
        out.push_back(1);
        out.insert(out.end(), input.begin(), input.end());
        reinterpret_cast<ArchiveHeader*>(out.data())->compressed_size = out.size();
    }
    return out;
}

// Reads the 8 plane archives of one channel and rebuilds its mapped residuals.
inline std::vector<uint8_t> decode_channel(std::span<const uint8_t> archive, size_t& cur, size_t n, uint32_t w,
                                           const std::vector<uint8_t>* extra = nullptr) {
    std::vector<uint8_t> r(n, 0), side(n);
    for (int bit = 7; bit >= 0; --bit) {
        const uint32_t len = take<uint32_t>(archive, cur);
        if (len > archive.size() - cur) throw std::runtime_error("Invalid IGDC image archive: plane");
        for (size_t i = 0; i < n; ++i)
            side[i] = static_cast<uint8_t>(std::min(3, r[i] >> (bit + 1)) | (extra ? ((*extra)[i] & 3) << 2 : 0));
        const std::vector<uint8_t> plane = igdc::decompress(archive.subspan(cur, len), CodingHint{w, side});
        cur += len;
        if (plane.size() != (n + 7) / 8) throw std::runtime_error("Invalid IGDC image archive: plane size");
        for (size_t i = 0; i < n; ++i)
            r[i] |= static_cast<uint8_t>(((plane[i >> 3] >> (i & 7)) & 1U) << bit);
    }
    return r;
}

inline std::vector<uint8_t> decompress(std::span<const uint8_t> archive) {
    size_t cur = 0;
    const ArchiveHeader hdr = take<ArchiveHeader>(archive, cur);
    const uint8_t flags = take<uint8_t>(archive, cur);
    if (flags == 1) {
        if (archive.size() - cur != hdr.original_size) throw std::runtime_error("Invalid IGDC image archive: stored size");
        return std::vector<uint8_t>(archive.begin() + static_cast<std::ptrdiff_t>(cur), archive.end());
    }
    if (flags != 0 && (flags < 2 || flags > 6)) throw std::runtime_error("Invalid IGDC image archive: flags");
    const bool cm = flags == 5 || flags == 6;
    const uint32_t hl = take<uint32_t>(archive, cur);
    if (hl > archive.size() - cur) throw std::runtime_error("Invalid IGDC image archive: header");
    std::vector<uint8_t> out(archive.begin() + static_cast<std::ptrdiff_t>(cur),
                             archive.begin() + static_cast<std::ptrdiff_t>(cur + hl));
    cur += hl;
    const uint32_t w = take<uint32_t>(archive, cur), h = take<uint32_t>(archive, cur);
    const uint8_t chans = take<uint8_t>(archive, cur);
    if (chans != 1 && chans != 3) throw std::runtime_error("Invalid IGDC image archive: channels");
    const size_t n = size_t(w) * h;
    if (hl + n * chans != hdr.original_size) throw std::runtime_error("Invalid IGDC image archive: size");

    if (flags == 4 || flags == 5) {
        if (chans != 3) throw std::runtime_error("Invalid IGDC image archive: cross-channel needs RGB");
        std::vector<uint8_t> v[3];
        std::vector<int16_t> errs[3];
        std::vector<uint8_t> r0;
        for (int c = 0; c < 3; ++c) {
            const ChannelConfig cf = ChannelConfig::from(take<uint8_t>(archive, cur));
            if (c == 0 && cf.cross) throw std::runtime_error("Invalid IGDC image archive: config");
            rcm::Side sd;
            if (c > 0) { sd.ref = &r0; sd.ref_w = w; sd.ref_h = h; }
            const std::vector<uint8_t> r = cm ? rcm::PlaneCoder(n).decode(archive, cur, w, h, sd) : decode_channel(archive, cur, n, w);
            if (c == 0) r0 = r;
            const std::vector<int16_t>* refs[2] = {&errs[0], &errs[1]};
            v[c] = unpredict_cfg(r, w, h, cf, refs, errs[c]);
            if (c > 0 && !cf.cross)
                for (size_t i = 0; i < n; ++i) v[c][i] = static_cast<uint8_t>(v[c][i] + v[0][i]);
        }
        out.resize(hl + n * 3);
        for (size_t i = 0; i < n; ++i) {
            uint8_t* p = out.data() + hl + i * 3;
            p[0] = v[1][i];
            p[1] = v[0][i];
            p[2] = v[2][i];
        }
        return out;
    }

    std::vector<std::vector<uint8_t>> chs(chans);
    for (uint8_t c = 0; c < chans; ++c) {
        uint8_t pred = flags == 2 ? 1 : 0;
        if (flags == 3 || flags == 6) {
            pred = take<uint8_t>(archive, cur);
            if (pred > 1) throw std::runtime_error("Invalid IGDC image archive: predictor");
        }
        std::vector<uint8_t> r(n, 0);
        std::vector<uint8_t> side(n);
        if (cm) r = rcm::PlaneCoder(n).decode(archive, cur, w, h, rcm::Side{});
        for (int bit = 7; bit >= 0 && !cm; --bit) {
            const uint32_t len = take<uint32_t>(archive, cur);
            if (len > archive.size() - cur) throw std::runtime_error("Invalid IGDC image archive: plane");
            for (size_t i = 0; i < n; ++i) side[i] = static_cast<uint8_t>(std::min(3, r[i] >> (bit + 1)));
            const std::vector<uint8_t> plane = igdc::decompress(archive.subspan(cur, len), CodingHint{w, side});
            cur += len;
            if (plane.size() != (n + 7) / 8) throw std::runtime_error("Invalid IGDC image archive: plane size");
            for (size_t i = 0; i < n; ++i)
                r[i] |= static_cast<uint8_t>(((plane[i >> 3] >> (i & 7)) & 1U) << bit);
        }
        chs[c] = pred ? unpredict_blend(r, w, h) : unpredict(r, w, h);
    }
    out.resize(hl + n * chans);
    for (size_t i = 0; i < n; ++i) {
        uint8_t* p = out.data() + hl + i * chans;
        if (chans == 1) { p[0] = chs[0][i]; continue; }
        p[1] = chs[0][i];
        p[0] = static_cast<uint8_t>(chs[1][i] + chs[0][i]);
        p[2] = static_cast<uint8_t>(chs[2][i] + chs[0][i]);
    }
    return out;
}

}  // namespace igdc::image
