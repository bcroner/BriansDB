#pragma once
// IGDC lossless video for planar YUV 4:2:0 frames (the layout of the
// decoded frames of almost every camera and streaming video).
//
// Each plane (Y, U, V) of each frame is coded like an image channel
// (image_codec.hpp): predict every sample, map the prediction errors to small
// numbers, split them into 8 bit planes and code each plane with the IGDC
// core and the adaptive fix-up coder (row and higher-bit-plane context).
//
// Prediction, chosen per plane and per frame (one byte):
//   0  MED (median edge detector), spatial only
//   1  blended spatial prediction (11 rules weighted by recent local error)
//   2  blended spatio-temporal prediction: the 11 spatial rules plus 8 rules
//      built from the previous frames (same position; the previous frame
//      corrected by the change already seen at the left, upper and gradient
//      neighbours; the average of the last two frames). Each rule's weight uses its recent error at the four
//      already-decoded neighbours and, at the same position, in the previous
//      frame, so static regions lean on the past and moving ones on space.
//   3  spatio-temporal blend on a motion-compensated reference: the previous
//      frame shifted per 16x16 luma block (8x8 chroma) by a vector found by
//      the encoder; the vectors are stored before the plane.
//
// Stream: "IGDV" | uint32 width | uint32 height | uint32 frames
//         | per frame: [uint32 mv_len | mv archive (only when a plane uses mode 3)]
//         | per plane: uint8 mode | 8 x (uint32 len | IGDC archive)
//
// From the second frame on, the fix-up coder's side information also carries
// the class (0, 1-2, 3-8, 9+) of the previous frame's error at the same sample.
#include "image_codec.hpp"
#include "residual_cm.hpp"

#include <algorithm>
#include <array>
#include <span>
#include <stdexcept>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace igdc::video {

constexpr int NT = image::NP + 8;

struct PlaneDims { uint32_t w, h; };

inline std::array<PlaneDims, 3> plane_dims(uint32_t w, uint32_t h) {
    return {PlaneDims{w, h}, PlaneDims{(w + 1) / 2, (h + 1) / 2}, PlaneDims{(w + 1) / 2, (h + 1) / 2}};
}

// Spatio-temporal blender for one plane; keeps each rule's error map from the
// previous frame.
struct TBlender {
    uint32_t w, h;
    std::vector<uint16_t> err, prev_err;
    bool have_prev = false;
    TBlender(uint32_t w_, uint32_t h_) : w(w_), h(h_), err(size_t(w_) * h_ * NT, 0), prev_err(size_t(w_) * h_ * NT, 0) {}

    void next_frame() {
        std::swap(err, prev_err);
        have_prev = true;
    }

    const std::vector<uint8_t>* ref2 = nullptr;  // two frames back (same position), if any

    uint8_t predict(const std::vector<uint8_t>& cur, const std::vector<uint8_t>& ref, uint32_t x, uint32_t y,
                    int p[NT]) const {
        auto at = [&](const std::vector<uint8_t>& v, int xx, int yy) -> int {
            if (xx < 0) xx = 0;
            if (xx >= int(w)) xx = int(w) - 1;
            if (yy < 0) yy = 0;
            return v[size_t(yy) * w + uint32_t(xx)];
        };
        const int X = int(x), Y = int(y);
        const int R = at(ref, X, Y);
        if (!x || !y) {
            for (int i = 0; i < NT; ++i) p[i] = R;
            return uint8_t(R);
        }
        const int W = at(cur, X - 1, Y), N = at(cur, X, Y - 1), NW = at(cur, X - 1, Y - 1), NE = at(cur, X + 1, Y - 1);
        const int WW = x > 1 ? at(cur, X - 2, Y) : W, NN = y > 1 ? at(cur, X, Y - 2) : N;
        image::Blender::rules(W, N, NW, NE, WW, NN, p);
        const int Rw = at(ref, X - 1, Y), Rn = at(ref, X, Y - 1), Rnw = at(ref, X - 1, Y - 1);
        int* t = p + image::NP;
        t[0] = R;
        t[1] = R + W - Rw;
        t[2] = R + N - Rn;
        t[3] = R + ((W - Rw) + (N - Rn)) / 2;
        t[4] = R + (W + N - NW) - (Rw + Rn - Rnw);
        t[5] = (R + image::med(uint8_t(W), uint8_t(N), uint8_t(NW)) + 1) / 2;
        const int R2 = ref2 ? at(*ref2, X, Y) : R;
        t[6] = (R + R2 + 1) / 2;   // average of the last two frames (smooths sensor noise)
        t[7] = R2 + W - (ref2 ? at(*ref2, X - 1, Y) : Rw);
        for (int i = image::NP; i < NT; ++i) p[i] = p[i] < 0 ? 0 : p[i] > 255 ? 255 : p[i];

        uint64_t num = 0, den = 0;
        const size_t q = NT;
        const size_t iW = (size_t(y) * w + x - 1) * q, iN = (size_t(y - 1) * w + x) * q,
                     iNW = (size_t(y - 1) * w + x - 1) * q, iNE = (size_t(y - 1) * w + (x + 1 < w ? x + 1 : x)) * q,
                     iC = (size_t(y) * w + x) * q;
        for (int i = 0; i < NT; ++i) {
            uint32_t e = 2u * err[iW + i] + 2u * err[iN + i] + err[iNW + i] + err[iNE + i];
            if (have_prev) e += 2u * prev_err[iC + i];
            const uint64_t wt = (1ull << 24) / (uint64_t(e) * e + 1);
            num += wt * uint64_t(p[i]);
            den += wt;
        }
        return uint8_t((num + den / 2) / den);
    }

    void update(uint32_t x, uint32_t y, const int p[NT], uint8_t actual) {
        const size_t i0 = (size_t(y) * w + x) * NT;
        for (int i = 0; i < NT; ++i) err[i0 + i] = uint16_t(p[i] > actual ? p[i] - actual : actual - p[i]);
    }
};

// ---------------- motion search (encoder) and compensation (both) ----------------
constexpr int MV_BLOCK = 16;   // luma block size (8 and +-16 were tried: no better)
constexpr int MV_RANGE = 8;    // +-pixels

inline std::vector<int8_t> motion_search(const std::vector<uint8_t>& cur, const std::vector<uint8_t>& ref, uint32_t w,
                                         uint32_t h) {
    const uint32_t bw = (w + MV_BLOCK - 1) / MV_BLOCK, bh = (h + MV_BLOCK - 1) / MV_BLOCK;
    std::vector<int8_t> mv(size_t(bw) * bh * 2, 0);
    for (uint32_t by = 0; by < bh; ++by)
        for (uint32_t bx = 0; bx < bw; ++bx) {
            uint64_t best = ~0ull;
            int bdx = 0, bdy = 0;
            for (int dy = -MV_RANGE; dy <= MV_RANGE; ++dy)
                for (int dx = -MV_RANGE; dx <= MV_RANGE; ++dx) {
                    uint64_t sad = 0;
                    for (uint32_t y = by * MV_BLOCK; y < std::min(h, (by + 1) * MV_BLOCK); y += 2)
                        for (uint32_t x = bx * MV_BLOCK; x < std::min(w, (bx + 1) * MV_BLOCK); x += 2) {
                            int sx = int(x) + dx, sy = int(y) + dy;
                            sx = sx < 0 ? 0 : sx >= int(w) ? int(w) - 1 : sx;
                            sy = sy < 0 ? 0 : sy >= int(h) ? int(h) - 1 : sy;
                            sad += uint64_t(std::abs(int(cur[size_t(y) * w + x]) - int(ref[size_t(sy) * w + uint32_t(sx)])));
                        }
                    sad += uint64_t(std::abs(dx) + std::abs(dy));  // prefer small vectors on ties
                    if (sad < best) { best = sad; bdx = dx; bdy = dy; }
                }
            mv[(size_t(by) * bw + bx) * 2] = int8_t(bdx);
            mv[(size_t(by) * bw + bx) * 2 + 1] = int8_t(bdy);
        }
    return mv;
}

// block: block size in this plane; scale: 1 for luma, 2 for chroma (vectors halved, rounded toward zero)
inline std::vector<uint8_t> compensate(const std::vector<uint8_t>& ref, uint32_t w, uint32_t h,
                                       const std::vector<int8_t>& mv, uint32_t mvbw, uint32_t block, int scale) {
    std::vector<uint8_t> out(ref.size());
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            const size_t b = (size_t(y / block) * mvbw + x / block) * 2;
            int sx = int(x) + mv[b] / scale, sy = int(y) + mv[b + 1] / scale;
            sx = sx < 0 ? 0 : sx >= int(w) ? int(w) - 1 : sx;
            sy = sy < 0 ? 0 : sy >= int(h) ? int(h) - 1 : sy;
            out[size_t(y) * w + x] = ref[size_t(sy) * w + uint32_t(sx)];
        }
    return out;
}

// ---------------- per-plane prediction ----------------
inline std::vector<uint8_t> predict_temporal(const std::vector<uint8_t>& cur, const std::vector<uint8_t>& ref, uint32_t w,
                                             uint32_t h, TBlender& tb) {
    std::vector<uint8_t> r(cur.size());
    int p[NT];
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            const size_t i = size_t(y) * w + x;
            r[i] = image::zigzag(static_cast<uint8_t>(cur[i] - tb.predict(cur, ref, x, y, p)));
            tb.update(x, y, p, cur[i]);
        }
    return r;
}

inline std::vector<uint8_t> unpredict_temporal(const std::vector<uint8_t>& r, const std::vector<uint8_t>& ref, uint32_t w,
                                               uint32_t h, TBlender& tb) {
    std::vector<uint8_t> cur(r.size());
    int p[NT];
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            const size_t i = size_t(y) * w + x;
            cur[i] = static_cast<uint8_t>(image::unzigzag(r[i]) + tb.predict(cur, ref, x, y, p));
            tb.update(x, y, p, cur[i]);
        }
    return cur;
}

// Keeps every plane's blender state (error maps) in step in both directions.
// Planes coded without the temporal blend still run it, so its error memory is
// always the same on both sides.
struct PlaneState {
    TBlender tb;
    std::vector<uint8_t> prev, prev2;
    std::vector<uint8_t> prev_cls;  // previous frame's error class per sample (0..3)
    std::vector<uint8_t> prev_r;    // previous frame's mapped residuals (context-model coder)
    std::unique_ptr<rcm::PlaneCoder> coder;   // maximum-compression mode only
    PlaneState(uint32_t w, uint32_t h) : tb(w, h) {}
};

template <typename T>
inline void put(std::vector<uint8_t>& o, T v) { image::put(o, v); }

// error class of a mapped residual: 0, 1-2, 3-8, 9+
inline std::vector<uint8_t> error_classes(const std::vector<uint8_t>& r) {
    std::vector<uint8_t> c(r.size());
    for (size_t i = 0; i < r.size(); ++i) c[i] = r[i] == 0 ? 0 : r[i] <= 2 ? 1 : r[i] <= 8 ? 2 : 3;
    return c;
}

// ---------------- core: any set of planes ----------------
// dims[c]: size of plane c; scale[c]: 1 when the plane has the luma resolution
// (plane 0 drives the motion search), 2 when it is subsampled by 2.
using Frame = std::vector<std::vector<uint8_t>>;

// cm: code the residuals with the context-model coder (residual_cm.hpp)
// instead of the IGDC bit planes (maximum-compression mode).
inline rcm::Side cm_side(const std::vector<PlaneState>& st, size_t c, size_t f, const std::vector<uint8_t>& r0,
                         const std::vector<PlaneDims>& dims, const std::vector<int>& scale) {
    rcm::Side s;
    if (f > 0) s.prev = &st[c].prev_r;
    if (c > 0) { s.ref = &r0; s.ref_w = dims[0].w; s.ref_h = dims[0].h; s.ref_scale = scale[c] / scale[0]; }
    return s;
}

inline void encode_planes(std::vector<uint8_t>& out, const std::vector<Frame>& frames,
                          const std::vector<PlaneDims>& dims, const std::vector<int>& scale, bool use_motion,
                          bool cm = false) {
    const size_t np = dims.size();
    std::vector<PlaneState> st;
    for (auto& d : dims) st.emplace_back(d.w, d.h);
    if (cm) for (size_t c = 0; c < np; ++c) st[c].coder = std::make_unique<rcm::PlaneCoder>(size_t(dims[c].w) * dims[c].h);
    std::vector<uint8_t> r0;
    const uint32_t w = dims[0].w, h = dims[0].h;
    const uint32_t mvbw = (w + MV_BLOCK - 1) / MV_BLOCK;
    for (size_t f = 0; f < frames.size(); ++f) {
        std::vector<int8_t> mv;
        if (f > 0 && use_motion) {
            mv = motion_search(frames[f][0], st[0].prev, w, h);
            const std::vector<uint8_t> mvb(mv.begin(), mv.end());
            const std::vector<uint8_t> a = igdc::compress(mvb, StreamType::GenericBinary);
            put<uint32_t>(out, uint32_t(a.size()));
            out.insert(out.end(), a.begin(), a.end());
        }
        for (size_t c = 0; c < np; ++c) {
            const PlaneDims d = dims[c];
            const uint32_t blk = uint32_t(MV_BLOCK / scale[c]);
            const std::vector<uint8_t>& cur = frames[f][c];
            std::vector<uint8_t> best_r;
            uint8_t mode = 0;
            double best_cost = 0;
            auto consider = [&](uint8_t m, std::vector<uint8_t>&& r) {
                const double cost = image::residual_cost(r);
                if (best_r.empty() || cost < best_cost) { best_cost = cost; best_r = std::move(r); mode = m; }
            };
            consider(0, image::predict(cur, d.w, d.h));
            consider(1, image::predict_blend(cur, d.w, d.h));
            st[c].tb.ref2 = f > 1 ? &st[c].prev2 : nullptr;
            if (f > 0) {
                TBlender t0 = st[c].tb;
                consider(2, predict_temporal(cur, st[c].prev, d.w, d.h, t0));
                if (use_motion) {
                    TBlender t1 = st[c].tb;
                    const auto ref = compensate(st[c].prev, d.w, d.h, mv, mvbw, blk, scale[c]);
                    consider(3, predict_temporal(cur, ref, d.w, d.h, t1));
                }
            }
            {   // advance the blender state exactly as the decoder will
                const std::vector<uint8_t> ref = (f > 0 && mode == 3) ? compensate(st[c].prev, d.w, d.h, mv, mvbw, blk, scale[c])
                                                                      : (f > 0 ? st[c].prev : cur);
                predict_temporal(cur, ref, d.w, d.h, st[c].tb);
                st[c].tb.next_frame();
            }
            out.push_back(mode);
            const std::vector<uint8_t> enc = cm ? st[c].coder->encode(best_r, d.w, d.h, cm_side(st, c, f, r0, dims, scale))
                                                : image::encode_channel(best_r, d.w, f > 0 ? &st[c].prev_cls : nullptr);
            out.insert(out.end(), enc.begin(), enc.end());
            if (cm) { if (c == 0) r0 = best_r; st[c].prev_r = best_r; }
            st[c].prev2 = std::move(st[c].prev);
            st[c].prev = cur;
            st[c].prev_cls = error_classes(best_r);
        }
    }
}

inline std::vector<Frame> decode_planes(std::span<const uint8_t> in, size_t& cur, uint32_t nf,
                                        const std::vector<PlaneDims>& dims, const std::vector<int>& scale,
                                        bool use_motion, bool cm = false) {
    const size_t np = dims.size();
    std::vector<PlaneState> st;
    for (auto& d : dims) st.emplace_back(d.w, d.h);
    if (cm) for (size_t c = 0; c < np; ++c) st[c].coder = std::make_unique<rcm::PlaneCoder>(size_t(dims[c].w) * dims[c].h);
    std::vector<uint8_t> r0;
    const uint32_t mvbw = (dims[0].w + MV_BLOCK - 1) / MV_BLOCK;
    std::vector<Frame> frames(nf, Frame(np));
    for (uint32_t f = 0; f < nf; ++f) {
        std::vector<int8_t> mv;
        if (f > 0 && use_motion) {
            const uint32_t len = image::take<uint32_t>(in, cur);
            if (len > in.size() - cur) throw std::runtime_error("IGDC video: truncated motion vectors");
            const std::vector<uint8_t> m = igdc::decompress(in.subspan(cur, len));
            cur += len;
            mv.assign(m.begin(), m.end());
            const uint32_t mvbh = (dims[0].h + MV_BLOCK - 1) / MV_BLOCK;
            if (mv.size() != size_t(mvbw) * mvbh * 2) throw std::runtime_error("IGDC video: bad motion vectors");
        }
        for (size_t c = 0; c < np; ++c) {
            const PlaneDims d = dims[c];
            const uint32_t blk = uint32_t(MV_BLOCK / scale[c]);
            const size_t n = size_t(d.w) * d.h;
            const uint8_t mode = image::take<uint8_t>(in, cur);
            if (mode > 3 || (f == 0 && mode > 1) || (mode == 3 && !use_motion))
                throw std::runtime_error("IGDC video: bad plane mode");
            const std::vector<uint8_t> r = cm ? st[c].coder->decode(in, cur, d.w, d.h, cm_side(st, c, f, r0, dims, scale))
                                              : image::decode_channel(in, cur, n, d.w, f > 0 ? &st[c].prev_cls : nullptr);
            if (r.size() != n) throw std::runtime_error("IGDC video: plane size");
            if (cm) { if (c == 0) r0 = r; st[c].prev_r = r; }
            st[c].prev_cls = error_classes(r);
            st[c].tb.ref2 = f > 1 ? &st[c].prev2 : nullptr;
            std::vector<uint8_t> ref;
            if (f > 0) ref = mode == 3 ? compensate(st[c].prev, d.w, d.h, mv, mvbw, blk, scale[c]) : st[c].prev;
            std::vector<uint8_t> v;
            if (mode == 0) v = image::unpredict(r, d.w, d.h);
            else if (mode == 1) v = image::unpredict_blend(r, d.w, d.h);
            else {
                TBlender t = st[c].tb;
                v = unpredict_temporal(r, ref, d.w, d.h, t);
            }
            predict_temporal(v, f > 0 ? ref : v, d.w, d.h, st[c].tb);
            st[c].tb.next_frame();
            st[c].prev2 = std::move(st[c].prev);
            st[c].prev = v;
            frames[f][c] = std::move(v);
        }
    }
    return frames;
}

// ---------------- planar YUV 4:2:0 ("IGDV"; "IGDX" = maximum-compression mode) ----------------
inline std::vector<uint8_t> encode(const std::vector<std::array<std::vector<uint8_t>, 3>>& frames, uint32_t w, uint32_t h,
                                   bool use_motion = true, bool cm = false) {
    const auto d3 = plane_dims(w, h);
    std::vector<uint8_t> out = {'I', 'G', 'D', uint8_t(cm ? 'X' : 'V')};
    put<uint32_t>(out, w);
    put<uint32_t>(out, h);
    put<uint32_t>(out, uint32_t(frames.size()));
    std::vector<Frame> fr;
    fr.reserve(frames.size());
    for (auto& f : frames) fr.push_back(Frame(f.begin(), f.end()));
    encode_planes(out, fr, {d3[0], d3[1], d3[2]}, {1, 2, 2}, use_motion, cm);
    return out;
}

inline std::vector<std::array<std::vector<uint8_t>, 3>> decode(std::span<const uint8_t> in, uint32_t& w, uint32_t& h,
                                                               bool use_motion = true) {
    if (in.size() < 16 || (std::memcmp(in.data(), "IGDV", 4) != 0 && std::memcmp(in.data(), "IGDX", 4) != 0))
        throw std::runtime_error("not an IGDV stream");
    const bool cm = in[3] == 'X';
    size_t cur = 4;
    w = image::take<uint32_t>(in, cur);
    h = image::take<uint32_t>(in, cur);
    const uint32_t nf = image::take<uint32_t>(in, cur);
    image::check_dims({w, h}, nf, in.size(), "IGDV");
    const auto d3 = plane_dims(w, h);
    auto fr = decode_planes(in, cur, nf, {d3[0], d3[1], d3[2]}, {1, 2, 2}, use_motion, cm);
    std::vector<std::array<std::vector<uint8_t>, 3>> frames(nf);
    for (uint32_t f = 0; f < nf; ++f)
        for (int c = 0; c < 3; ++c) frames[f][c] = std::move(fr[f][c]);
    return frames;
}

// ---------------- interleaved frames, any channel count ("IGDP") ----------------
// The layout the media database stores: width x height x channels bytes per
// frame, frames back to back. Every channel becomes a full-resolution plane;
// with 3 or more channels, the first three (R, G, B) are coded as G, R-G, B-G,
// which is exactly reversible.
// Stream: "IGDP" | uint32 width | uint32 height | uint32 frames | uint32 channels
//         | uint8 flags (bit 0: motion compensation, bit 1: context-model coder) | planes as above
inline std::vector<uint8_t> encode_interleaved(std::span<const uint8_t> raw, uint32_t w, uint32_t h, uint32_t frames,
                                               uint32_t channels, bool use_motion = true, bool cm = false) {
    const size_t n = size_t(w) * h, fb = n * channels;
    if (channels == 0 || channels > 255 || raw.size() != fb * frames) throw std::invalid_argument("IGDP: size mismatch");
    std::vector<uint8_t> out = {'I', 'G', 'D', 'P'};
    put<uint32_t>(out, w);
    put<uint32_t>(out, h);
    put<uint32_t>(out, frames);
    put<uint32_t>(out, channels);
    out.push_back(uint8_t((use_motion ? 1 : 0) | (cm ? 2 : 0)));
    std::vector<Frame> fr(frames, Frame(channels, std::vector<uint8_t>(n)));
    for (uint32_t f = 0; f < frames; ++f) {
        const uint8_t* p = raw.data() + f * fb;
        for (size_t i = 0; i < n; ++i)
            for (uint32_t c = 0; c < channels; ++c) fr[f][c][i] = p[i * channels + c];
        if (channels >= 3)
            for (size_t i = 0; i < n; ++i) {
                const uint8_t r = fr[f][0][i], g = fr[f][1][i], b = fr[f][2][i];
                fr[f][0][i] = g;
                fr[f][1][i] = static_cast<uint8_t>(r - g);
                fr[f][2][i] = static_cast<uint8_t>(b - g);
            }
    }
    encode_planes(out, fr, std::vector<PlaneDims>(channels, PlaneDims{w, h}), std::vector<int>(channels, 1), use_motion, cm);
    return out;
}

inline bool is_interleaved_stream(std::span<const uint8_t> in) {
    return in.size() >= 21 && std::memcmp(in.data(), "IGDP", 4) == 0;
}

// Returns all frames back to back, interleaved, exactly as given to encode_interleaved.
inline std::vector<uint8_t> decode_interleaved(std::span<const uint8_t> in, uint32_t& w, uint32_t& h, uint32_t& frames,
                                               uint32_t& channels) {
    if (!is_interleaved_stream(in)) throw std::runtime_error("not an IGDP stream");
    size_t cur = 4;
    w = image::take<uint32_t>(in, cur);
    h = image::take<uint32_t>(in, cur);
    frames = image::take<uint32_t>(in, cur);
    channels = image::take<uint32_t>(in, cur);
    const uint8_t flags = image::take<uint8_t>(in, cur);
    if (channels == 0 || channels > 255) throw std::runtime_error("IGDP: bad header");
    image::check_dims({w, h, channels}, frames, in.size(), "IGDP");
    const size_t n = size_t(w) * h, fb = n * channels;
    auto fr = decode_planes(in, cur, frames, std::vector<PlaneDims>(channels, PlaneDims{w, h}),
                            std::vector<int>(channels, 1), (flags & 1) != 0, (flags & 2) != 0);
    std::vector<uint8_t> raw(fb * frames);
    for (uint32_t f = 0; f < frames; ++f) {
        uint8_t* p = raw.data() + f * fb;
        for (size_t i = 0; i < n; ++i) {
            if (channels >= 3) {
                const uint8_t g = fr[f][0][i];
                p[i * channels + 0] = static_cast<uint8_t>(fr[f][1][i] + g);
                p[i * channels + 1] = g;
                p[i * channels + 2] = static_cast<uint8_t>(fr[f][2][i] + g);
                for (uint32_t c = 3; c < channels; ++c) p[i * channels + c] = fr[f][c][i];
            } else {
                for (uint32_t c = 0; c < channels; ++c) p[i * channels + c] = fr[f][c][i];
            }
        }
    }
    return raw;
}

}  // namespace igdc::video
