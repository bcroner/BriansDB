#pragma once
// IGDC live mode: fast lossless coding of images, video and volumes built on
// the stripe kernel of live_kernel.h. Each plane is cut into stripes of
// STRIPE rows that are coded independently, in parallel on as many threads
// as asked for (the cores of the target machine).
//
// Plane segment: uint32 stripe count | uint32 byte size per stripe | stripes.
// Streams:
//   video (planar YUV 4:2:0):  "IGDL" | uint32 w, h, frames | per frame Y, U, V segments
//   image (PGM/PPM):            ArchiveHeader(type ImageLive) | uint32 header_len | PNM header
//                               | uint32 w, h | uint8 channels | channel segments (G, R-G, B-G)
//   volume:                     "IGDK" | uint32 w, h, d, frames, channels | per frame, per channel,
//                               per slice z a segment of the w x h slice (with 3+ channels: G, R-G,
//                               B-G). A slice's "previous frame" for the temporal predictor is the
//                               slice below it; slice 0 uses slice 0 of the previous frame.
#include "igdc.hpp"
#include "image_codec.hpp"
#include "live_kernel.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

namespace igdc::live {

constexpr uint32_t STRIPE = 16;

inline unsigned default_threads() { return std::max(1u, std::thread::hardware_concurrency()); }

template <class F>
inline void parallel_for(size_t n, unsigned threads, F&& f) {
    threads = std::max(1u, std::min<unsigned>(threads, unsigned(n)));
    if (threads == 1) { for (size_t i = 0; i < n; ++i) f(i); return; }
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t)
        pool.emplace_back([&, t] { for (size_t i = t; i < n; i += threads) f(i); });
    for (auto& th : pool) th.join();
}

inline void encode_plane(std::vector<uint8_t>& out, const uint8_t* cur, const uint8_t* prev, uint32_t w, uint32_t h,
                         unsigned threads) {
    const uint32_t ns = (h + STRIPE - 1) / STRIPE;
    std::vector<std::vector<uint8_t>> seg(ns);
    parallel_for(ns, threads, [&](size_t s) {
        const uint32_t y0 = uint32_t(s) * STRIPE, y1 = std::min(h, y0 + STRIPE);
        seg[s].resize(size_t(w) * (y1 - y0) * 4 + w / LIVE_BLOCK + 16);
        std::vector<uint8_t> modes(w / LIVE_BLOCK + 1);
        seg[s].resize(live_encode_stripe(cur, prev, w, y0, y1, seg[s].data(), modes.data()));
    });
    image::put<uint32_t>(out, ns);
    for (auto& s : seg) image::put<uint32_t>(out, uint32_t(s.size()));
    for (auto& s : seg) out.insert(out.end(), s.begin(), s.end());
}

inline void decode_plane(std::span<const uint8_t> in, size_t& at, uint8_t* cur, const uint8_t* prev, uint32_t w, uint32_t h,
                         unsigned threads) {
    const uint32_t ns = image::take<uint32_t>(in, at);
    if (ns != (h + STRIPE - 1) / STRIPE) throw std::runtime_error("IGDC live: bad stripe count");
    std::vector<size_t> off(ns + 1, 0);
    for (uint32_t s = 0; s < ns; ++s) off[s + 1] = off[s] + image::take<uint32_t>(in, at);
    if (off[ns] > in.size() - at) throw std::runtime_error("IGDC live: truncated plane");
    const uint8_t* base = in.data() + at;
    parallel_for(ns, threads, [&](size_t s) {
        const uint32_t y0 = uint32_t(s) * STRIPE, y1 = std::min(h, y0 + STRIPE);
        std::vector<uint8_t> modes(w / LIVE_BLOCK + 1);
        live_decode_stripe(base + off[s], off[s + 1] - off[s], cur, prev, w, y0, y1, modes.data());
    });
    at += off[ns];
}

// ---------------- video, planar YUV 4:2:0 ----------------
using Yuv = std::array<std::vector<uint8_t>, 3>;
inline std::array<std::pair<uint32_t, uint32_t>, 3> yuv_dims(uint32_t w, uint32_t h) {
    return {{{w, h}, {(w + 1) / 2, (h + 1) / 2}, {(w + 1) / 2, (h + 1) / 2}}};
}

inline std::vector<uint8_t> encode_video(const std::vector<Yuv>& frames, uint32_t w, uint32_t h, unsigned threads = default_threads()) {
    std::vector<uint8_t> out = {'I', 'G', 'D', 'L'};
    image::put<uint32_t>(out, w); image::put<uint32_t>(out, h); image::put<uint32_t>(out, uint32_t(frames.size()));
    const auto d = yuv_dims(w, h);
    for (size_t f = 0; f < frames.size(); ++f)
        for (int c = 0; c < 3; ++c)
            encode_plane(out, frames[f][c].data(), f ? frames[f - 1][c].data() : nullptr, d[c].first, d[c].second, threads);
    return out;
}

inline std::vector<Yuv> decode_video(std::span<const uint8_t> in, uint32_t& w, uint32_t& h, unsigned threads = default_threads()) {
    if (in.size() < 16 || std::memcmp(in.data(), "IGDL", 4) != 0) throw std::runtime_error("not an IGDL stream");
    size_t at = 4;
    w = image::take<uint32_t>(in, at); h = image::take<uint32_t>(in, at);
    const uint32_t nf = image::take<uint32_t>(in, at);
    if (uint64_t(w) * h * nf > (1ull << 36)) throw std::runtime_error("IGDL: bad header");
    const auto d = yuv_dims(w, h);
    std::vector<Yuv> frames(nf);
    for (uint32_t f = 0; f < nf; ++f)
        for (int c = 0; c < 3; ++c) {
            frames[f][c].resize(size_t(d[c].first) * d[c].second);
            decode_plane(in, at, frames[f][c].data(), f ? frames[f - 1][c].data() : nullptr, d[c].first, d[c].second, threads);
        }
    return frames;
}

// ---------------- images (8-bit PGM/PPM) ----------------
inline std::vector<uint8_t> compress_image(std::span<const uint8_t> input, unsigned threads = default_threads()) {
    ArchiveHeader hdr{};
    hdr.type = StreamType::ImageLive;
    hdr.original_size = input.size();
    std::vector<uint8_t> out;
    image::put(out, hdr);
    const image::PnmInfo info = image::parse_pnm(input);
    if (!info.ok) { out.push_back(1); out.insert(out.end(), input.begin(), input.end()); return out; }
    out.push_back(0);
    const uint32_t w = info.width, h = info.height;
    const size_t n = size_t(w) * h;
    image::put<uint32_t>(out, uint32_t(info.header_len));
    out.insert(out.end(), input.begin(), input.begin() + std::ptrdiff_t(info.header_len));
    image::put<uint32_t>(out, w); image::put<uint32_t>(out, h);
    out.push_back(info.channels);
    const uint8_t* px = input.data() + info.header_len;
    std::vector<uint8_t> pl(n);
    for (uint8_t c = 0; c < info.channels; ++c) {
        for (size_t i = 0; i < n; ++i) {
            if (info.channels == 1) { pl[i] = px[i]; continue; }
            const uint8_t g = px[3 * i + 1];
            pl[i] = c == 0 ? g : uint8_t(px[3 * i + (c == 1 ? 0 : 2)] - g);
        }
        encode_plane(out, pl.data(), nullptr, w, h, threads);
    }
    reinterpret_cast<ArchiveHeader*>(out.data())->compressed_size = out.size();
    return out;
}

inline std::vector<uint8_t> decompress_image(std::span<const uint8_t> archive, unsigned threads = default_threads()) {
    size_t at = 0;
    const ArchiveHeader hdr = image::take<ArchiveHeader>(archive, at);
    const uint8_t flags = image::take<uint8_t>(archive, at);
    if (flags == 1) return std::vector<uint8_t>(archive.begin() + std::ptrdiff_t(at), archive.end());
    if (flags != 0) throw std::runtime_error("IGDC live image: flags");
    const uint32_t hl = image::take<uint32_t>(archive, at);
    if (hl > archive.size() - at) throw std::runtime_error("IGDC live image: header");
    std::vector<uint8_t> out(archive.begin() + std::ptrdiff_t(at), archive.begin() + std::ptrdiff_t(at + hl));
    at += hl;
    const uint32_t w = image::take<uint32_t>(archive, at), h = image::take<uint32_t>(archive, at);
    const uint8_t ch = image::take<uint8_t>(archive, at);
    const size_t n = size_t(w) * h;
    if ((ch != 1 && ch != 3) || hl + n * ch != hdr.original_size) throw std::runtime_error("IGDC live image: size");
    std::vector<std::vector<uint8_t>> pl(ch, std::vector<uint8_t>(n));
    for (uint8_t c = 0; c < ch; ++c) decode_plane(archive, at, pl[c].data(), nullptr, w, h, threads);
    out.resize(hl + n * ch);
    for (size_t i = 0; i < n; ++i) {
        uint8_t* p = out.data() + hl + i * ch;
        if (ch == 1) { p[0] = pl[0][i]; continue; }
        p[1] = pl[0][i];
        p[0] = uint8_t(pl[1][i] + pl[0][i]);
        p[2] = uint8_t(pl[2][i] + pl[0][i]);
    }
    return out;
}

// ---------------- volumes (3D / 4D), layout as in volume_codec.hpp ----------------
inline std::vector<uint8_t> encode_volume(std::span<const uint8_t> raw, uint32_t w, uint32_t h, uint32_t d, uint32_t frames,
                                          uint32_t channels, unsigned threads = default_threads()) {
    const size_t n = size_t(w) * h * d, fb = n * channels;
    if (channels == 0 || channels > 255 || raw.size() != fb * frames) throw std::invalid_argument("IGDK: size mismatch");
    std::vector<uint8_t> out = {'I', 'G', 'D', 'K'};
    for (uint32_t v : {w, h, d, frames, channels})
        for (int b = 0; b < 4; ++b) out.push_back(uint8_t(v >> (8 * b)));
    std::vector<std::vector<uint8_t>> prev(channels), cur(channels, std::vector<uint8_t>(n));
    for (uint32_t f = 0; f < frames; ++f) {
        const uint8_t* fp = raw.data() + f * fb;
        for (uint32_t c = 0; c < channels; ++c) {
            for (size_t i = 0; i < n; ++i) {
                const uint8_t v = fp[i * channels + c];
                if (channels >= 3 && c < 3) {
                    const uint8_t g = fp[i * channels + 1];
                    cur[c][i] = c == 0 ? g : uint8_t(fp[i * channels + (c == 1 ? 0 : 2)] - g);
                } else cur[c][i] = v;
            }
            const size_t wh = size_t(w) * h;
            for (uint32_t z = 0; z < d; ++z) {
                const uint8_t* ref = z ? cur[c].data() + (z - 1) * wh : (f ? prev[c].data() : nullptr);
                encode_plane(out, cur[c].data() + z * wh, ref, w, h, threads);
            }
        }
        std::swap(prev, cur);
        for (auto& v : cur) v.resize(n);
    }
    return out;
}

inline std::vector<uint8_t> decode_volume(std::span<const uint8_t> in, uint32_t& w, uint32_t& h, uint32_t& d, uint32_t& frames,
                                          uint32_t& channels, unsigned threads = default_threads()) {
    if (in.size() < 24 || std::memcmp(in.data(), "IGDK", 4) != 0) throw std::runtime_error("not an IGDK stream");
    size_t at = 4;
    w = image::take<uint32_t>(in, at); h = image::take<uint32_t>(in, at); d = image::take<uint32_t>(in, at);
    frames = image::take<uint32_t>(in, at); channels = image::take<uint32_t>(in, at);
    if (channels == 0 || channels > 255 || uint64_t(w) * h * d * channels * frames > (1ull << 36)) throw std::runtime_error("IGDK: bad header");
    const size_t n = size_t(w) * h * d, fb = n * channels;
    std::vector<uint8_t> raw(fb * frames);
    std::vector<std::vector<uint8_t>> prev(channels), cur(channels, std::vector<uint8_t>(n));
    for (uint32_t f = 0; f < frames; ++f) {
        const size_t wh = size_t(w) * h;
        for (uint32_t c = 0; c < channels; ++c)
            for (uint32_t z = 0; z < d; ++z) {
                const uint8_t* ref = z ? cur[c].data() + (z - 1) * wh : (f ? prev[c].data() : nullptr);
                decode_plane(in, at, cur[c].data() + z * wh, ref, w, h, threads);
            }
        uint8_t* fp = raw.data() + f * fb;
        for (size_t i = 0; i < n; ++i)
            for (uint32_t c = 0; c < channels; ++c) {
                if (channels >= 3 && c < 3) {
                    const uint8_t g = cur[0][i];
                    fp[i * channels + (c == 0 ? 1 : c == 1 ? 0 : 2)] = c == 0 ? g : uint8_t(cur[c][i] + g);
                } else fp[i * channels + c] = cur[c][i];
            }
        std::swap(prev, cur);
        for (auto& v : cur) v.resize(n);
    }
    return raw;
}

}  // namespace igdc::live
