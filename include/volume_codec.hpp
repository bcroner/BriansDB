#pragma once
// IGDC lossless volume codec for 3D scenes and 4D (3D over time) sequences,
// maximum-compression mode. Layout of the raw data: frames, then slices (z),
// rows (y), columns (x), channels interleaved:
//   raw[(((f * d + z) * h + y) * w + x) * channels + c]
// With 3 or more channels the first three are coded as G, R-G, B-G.
//
// Each channel of each frame is predicted with one of (chosen by the encoder,
// one byte per channel and frame):
//   0  MED inside the slice (x, y)
//   1  Lorenzo predictor over x, y, z: the sum of the 7 neighbours of the
//      cube's corner with alternating signs (exact for linear fields)
//   2  Lorenzo over x, y, z and time (15 neighbours; frames after the first)
//   3  previous frame plus the in-slice MED of the change between frames
// and the mapped errors are coded by the context model of residual_cm.hpp,
// with the previous frame's errors, the errors one slice down and, for the
// colour differences, the G channel's errors as context.
//
// Stream: "IGDS" | uint32 w, h, d, frames, channels
//         | per frame, per channel: uint8 mode | residual segment
#include "image_codec.hpp"
#include "residual_cm.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace igdc::volume {

namespace detail {

struct Geo { uint32_t w, h, d; size_t wh, n; };

inline int clamp8(int v) { return std::clamp(v, 0, 255); }

// Prediction for sample i of v (all samples before i already final); pv: previous frame or null.
inline int predict(int mode, const uint8_t* v, const uint8_t* pv, const Geo& g, uint32_t x, uint32_t y, uint32_t z, size_t i) {
    auto at = [&](const uint8_t* a, int dx, int dy, int dz) -> int {
        return a[i - size_t(dx) - size_t(dy) * g.w - size_t(dz) * g.wh];
    };
    if (mode == 0 || mode == 3) {
        auto med = [&](const uint8_t* a) -> int {
            if (x == 0 && y == 0) return 0;
            if (y == 0) return at(a, 1, 0, 0);
            if (x == 0) return at(a, 0, 1, 0);
            return image::med(uint8_t(at(a, 1, 0, 0)), uint8_t(at(a, 0, 1, 0)), uint8_t(at(a, 1, 1, 0)));
        };
        if (mode == 0 || !pv) return med(v);
        // previous frame + MED of the frame difference
        auto dmed = [&]() -> int {
            if (x == 0 && y == 0) return 0;
            auto dd = [&](int dx, int dy) { return at(v, dx, dy, 0) - at(pv, dx, dy, 0); };
            if (y == 0) return dd(1, 0);
            if (x == 0) return dd(0, 1);
            const int a = dd(1, 0), b = dd(0, 1), c = dd(1, 1);
            if (c >= std::max(a, b)) return std::min(a, b);
            if (c <= std::min(a, b)) return std::max(a, b);
            return a + b - c;
        };
        return clamp8(pv[i] + dmed());
    }
    // Lorenzo over the available axes among x, y, z (and t for mode 2)
    const bool ax[3] = {x > 0, y > 0, z > 0};
    const bool use_t = mode == 2 && pv;
    int sum = 0;
    for (int m = 1; m < (use_t ? 16 : 8); ++m) {
        bool ok = true;
        int dx = 0, dy = 0, dz = 0, bits = 0;
        for (int a = 0; a < 3; ++a)
            if (m >> a & 1) { if (!ax[a]) { ok = false; break; } (a == 0 ? dx : a == 1 ? dy : dz) = 1; ++bits; }
        if (!ok) continue;
        const bool t = (m >> 3) & 1;
        if (t) ++bits;
        const int val = at(t ? pv : v, dx, dy, dz);
        sum += (bits & 1) ? val : -val;
    }
    return clamp8(sum);
}

inline void put32(std::vector<uint8_t>& o, uint32_t v) { for (int b = 0; b < 4; ++b) o.push_back(uint8_t(v >> (8 * b))); }

}  // namespace detail

inline std::vector<uint8_t> encode(std::span<const uint8_t> raw, uint32_t w, uint32_t h, uint32_t d, uint32_t frames,
                                   uint32_t channels) {
    using namespace detail;
    const Geo g{w, h, d, size_t(w) * h, size_t(w) * h * d};
    if (channels == 0 || channels > 255 || raw.size() != g.n * channels * frames) throw std::invalid_argument("IGDS: size mismatch");
    std::vector<uint8_t> out = {'I', 'G', 'D', 'S'};
    for (uint32_t v : {w, h, d, frames, channels}) put32(out, v);
    if (g.n == 0 || frames == 0) return out;
    std::vector<std::unique_ptr<rcm::PlaneCoder>> coders;
    for (uint32_t c = 0; c < channels; ++c) coders.push_back(std::make_unique<rcm::PlaneCoder>(g.n));
    std::vector<std::vector<uint8_t>> prev(channels), prev_r(channels);
    std::vector<uint8_t> cur(g.n), r(g.n), best_r, r0;
    const size_t fb = g.n * channels;
    for (uint32_t f = 0; f < frames; ++f) {
        const uint8_t* fp = raw.data() + f * fb;
        for (uint32_t c = 0; c < channels; ++c) {
            for (size_t i = 0; i < g.n; ++i) {
                uint8_t v = fp[i * channels + c];
                if (channels >= 3 && c < 3) {
                    const uint8_t gg = fp[i * channels + 1];
                    v = c == 0 ? gg : uint8_t(fp[i * channels + (c == 1 ? 0 : 2)] - gg);
                }
                cur[i] = v;
            }
            const uint8_t* pv = f > 0 ? prev[c].data() : nullptr;
            uint8_t mode = 0;
            double best = 0;
            for (int m = 0; m < 4; ++m) {
                if ((m == 2 || m == 3) && !pv) continue;
                if (m == 1 && d < 2) continue;
                size_t i = 0;
                for (uint32_t z = 0; z < d; ++z)
                    for (uint32_t y = 0; y < h; ++y)
                        for (uint32_t x = 0; x < w; ++x, ++i)
                            r[i] = image::zigzag(uint8_t(cur[i] - predict(m, cur.data(), pv, g, x, y, z, i)));
                const double cost = image::residual_cost(r);
                if (best_r.empty() || cost < best) { best = cost; best_r = r; mode = uint8_t(m); }
            }
            rcm::Side s;
            if (f > 0) s.prev = &prev_r[c];
            if (c > 0) { s.ref = &r0; s.ref_w = w; s.ref_h = h * d; }
            s.zoff = d > 1 ? g.wh : 0;
            out.push_back(mode);
            const auto enc = coders[c]->encode(best_r, w, h * d, s);
            out.insert(out.end(), enc.begin(), enc.end());
            if (c == 0) r0 = best_r;
            prev_r[c] = best_r;
            prev[c] = cur;
            best_r.clear();
        }
    }
    return out;
}

inline bool is_volume_stream(std::span<const uint8_t> in) { return in.size() >= 24 && std::memcmp(in.data(), "IGDS", 4) == 0; }

inline std::vector<uint8_t> decode(std::span<const uint8_t> in, uint32_t& w, uint32_t& h, uint32_t& d, uint32_t& frames,
                                   uint32_t& channels) {
    using namespace detail;
    if (!is_volume_stream(in)) throw std::runtime_error("not an IGDS stream");
    size_t cur_at = 4;
    w = image::take<uint32_t>(in, cur_at); h = image::take<uint32_t>(in, cur_at); d = image::take<uint32_t>(in, cur_at);
    frames = image::take<uint32_t>(in, cur_at); channels = image::take<uint32_t>(in, cur_at);
    if (channels == 0 || channels > 255) throw std::runtime_error("IGDS: bad header");
    image::check_dims({w, h, d, channels}, frames, in.size(), "IGDS");
    const Geo g{w, h, d, size_t(w) * h, size_t(w) * h * d};
    const size_t fb = g.n * channels;
    std::vector<uint8_t> raw(fb * frames);
    if (g.n == 0 || frames == 0) return raw;
    std::vector<std::unique_ptr<rcm::PlaneCoder>> coders;
    for (uint32_t c = 0; c < channels; ++c) coders.push_back(std::make_unique<rcm::PlaneCoder>(g.n));
    std::vector<std::vector<uint8_t>> prev(channels), prev_r(channels), planes(channels);
    std::vector<uint8_t> r0;
    for (uint32_t f = 0; f < frames; ++f) {
        for (uint32_t c = 0; c < channels; ++c) {
            const uint8_t mode = image::take<uint8_t>(in, cur_at);
            if (mode > 3 || (f == 0 && mode >= 2)) throw std::runtime_error("IGDS: bad mode");
            rcm::Side s;
            if (f > 0) s.prev = &prev_r[c];
            if (c > 0) { s.ref = &r0; s.ref_w = w; s.ref_h = h * d; }
            s.zoff = d > 1 ? g.wh : 0;
            const std::vector<uint8_t> r = coders[c]->decode(in, cur_at, w, h * d, s);
            std::vector<uint8_t> v(g.n);
            const uint8_t* pv = f > 0 ? prev[c].data() : nullptr;
            size_t i = 0;
            for (uint32_t z = 0; z < d; ++z)
                for (uint32_t y = 0; y < h; ++y)
                    for (uint32_t x = 0; x < w; ++x, ++i)
                        v[i] = uint8_t(image::unzigzag(r[i]) + predict(mode, v.data(), pv, g, x, y, z, i));
            if (c == 0) r0 = r;
            prev_r[c] = r;
            prev[c] = v;
            planes[c] = std::move(v);
        }
        uint8_t* fp = raw.data() + f * fb;
        for (size_t i = 0; i < g.n; ++i)
            for (uint32_t c = 0; c < channels; ++c) {
                uint8_t v = planes[c][i];
                if (channels >= 3 && c < 3) {
                    const uint8_t gg = planes[0][i];
                    v = c == 0 ? gg : uint8_t(planes[c][i] + gg);
                    fp[i * channels + (c == 0 ? 1 : c == 1 ? 0 : 2)] = v;
                    continue;
                }
                fp[i * channels + c] = v;
            }
    }
    return raw;
}

}  // namespace igdc::volume
