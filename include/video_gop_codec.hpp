
#pragma once

#include "igdc.hpp"
#include "transforms.hpp"
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

namespace igdc {

#pragma pack(push, 1)
struct ChangedPixelDelta {
    uint32_t pixel_index; // Linear pixel offset in 4K frame
    uint8_t dy;           // Reversible Y delta
    uint8_t du;           // Reversible U (Co) delta
    uint8_t dv;           // Reversible V (Cg) delta
};

struct VideoGopHeader {
    uint32_t width = 3840;
    uint32_t height = 2160;
    uint16_t fps = 60;
    uint16_t frame_count = 180; // 3 seconds @ 60 fps = 1 I-frame + 179 S-frames
    uint32_t iframe_igdc_size = 0;
};
#pragma pack(pop)

// Encode up to 180 RGB24 frames (3-second GOP @ 60fps):
// Frame 0 -> Lossless YUV (YCoCg-R) I-Frame compressed with IGDC
// Frames 1..N-1 -> Sparse S-Frames recording only changed pixels via IGDC
inline std::vector<uint8_t> compress_video_gop_lossless(const std::vector<std::vector<uint8_t>>& rgb_frames,
                                                        uint32_t width,
                                                        uint32_t height,
                                                        uint16_t fps = 60) {
    if (rgb_frames.empty() || rgb_frames.size() > 180) {
        throw std::invalid_argument("Video GOP must contain 1 to 180 frames (3s @ 60fps)");
    }

    const size_t pixels = static_cast<size_t>(width) * height;
    const size_t frame_bytes = pixels * 3;
    for (const auto& f : rgb_frames) {
        if (f.size() != frame_bytes) {
            throw std::invalid_argument("Frame buffer size does not match width * height * 3");
        }
    }

    VideoGopHeader gop{};
    gop.width = width;
    gop.height = height;
    gop.fps = fps;
    gop.frame_count = static_cast<uint16_t>(rgb_frames.size());

    // 1. Frame 0: Lossless YUV (YCoCg-R) I-Frame
    std::vector<uint8_t> prev_yuv = forward_video4k_transform(rgb_frames[0]);
    std::vector<uint8_t> iframe_blob = igdc::compress(prev_yuv, StreamType::Database);
    gop.iframe_igdc_size = static_cast<uint32_t>(iframe_blob.size());

    // 2. Frames 1..179: Signal-delta S-Frames (record only changed pixels from previous frame)
    std::vector<std::vector<uint8_t>> sframe_blobs;
    sframe_blobs.reserve(rgb_frames.size() - 1);

    for (size_t f = 1; f < rgb_frames.size(); ++f) {
        std::vector<uint8_t> cur_yuv = forward_video4k_transform(rgb_frames[f]);
        std::vector<ChangedPixelDelta> changes;

        const uint8_t* py = prev_yuv.data();
        const uint8_t* pu = prev_yuv.data() + pixels;
        const uint8_t* pv = prev_yuv.data() + (2 * pixels);

        const uint8_t* cy = cur_yuv.data();
        const uint8_t* cu = cur_yuv.data() + pixels;
        const uint8_t* cv = cur_yuv.data() + (2 * pixels);

        for (uint32_t p = 0; p < pixels; ++p) {
            if (cy[p] != py[p] || cu[p] != pu[p] || cv[p] != pv[p]) {
                changes.push_back(ChangedPixelDelta{
                    p,
                    static_cast<uint8_t>(cy[p] - py[p]),
                    static_cast<uint8_t>(cu[p] - pu[p]),
                    static_cast<uint8_t>(cv[p] - pv[p])
                });
            }
        }

        const uint8_t* raw_ptr = reinterpret_cast<const uint8_t*>(changes.data());
        const size_t raw_len = changes.size() * sizeof(ChangedPixelDelta);
        sframe_blobs.push_back(igdc::compress(std::span<const uint8_t>(raw_ptr, raw_len), StreamType::Database));

        prev_yuv = std::move(cur_yuv);
    }

    // Serialize GOP container
    size_t total_size = sizeof(VideoGopHeader) + iframe_blob.size() +
                        (sframe_blobs.size() * sizeof(uint32_t));
    for (const auto& sb : sframe_blobs) total_size += sb.size();

    std::vector<uint8_t> out(total_size);
    size_t cursor = 0;

    std::memcpy(out.data() + cursor, &gop, sizeof(VideoGopHeader));
    cursor += sizeof(VideoGopHeader);

    std::memcpy(out.data() + cursor, iframe_blob.data(), iframe_blob.size());
    cursor += iframe_blob.size();

    for (const auto& sb : sframe_blobs) {
        const uint32_t sz = static_cast<uint32_t>(sb.size());
        std::memcpy(out.data() + cursor, &sz, sizeof(uint32_t));
        cursor += sizeof(uint32_t);
        if (sz > 0) {
            std::memcpy(out.data() + cursor, sb.data(), sz);
            cursor += sz;
        }
    }

    return out;
}

// Decode 3-second GOP back to exact lossless RGB24 frames
inline std::vector<std::vector<uint8_t>> decompress_video_gop_lossless(std::span<const uint8_t> gop_archive) {
    if (gop_archive.size() < sizeof(VideoGopHeader)) {
        throw std::runtime_error("Invalid VideoGopArchive: header too small");
    }

    VideoGopHeader gop{};
    std::memcpy(&gop, gop_archive.data(), sizeof(VideoGopHeader));
    size_t cursor = sizeof(VideoGopHeader);

    const size_t pixels = static_cast<size_t>(gop.width) * gop.height;
    std::vector<std::vector<uint8_t>> frames;
    frames.reserve(gop.frame_count);
    if (gop.iframe_igdc_size > gop_archive.size() - cursor) throw std::runtime_error("Invalid VideoGopArchive: truncated");

    // 1. Restore Frame 0 (I-Frame)
    std::vector<uint8_t> cur_yuv = igdc::decompress(gop_archive.subspan(cursor, gop.iframe_igdc_size));
    cursor += gop.iframe_igdc_size;
    if (cur_yuv.size() != pixels * 3) throw std::runtime_error("Invalid VideoGopArchive: frame size");
    frames.push_back(inverse_video4k_transform(cur_yuv));

    // 2. Apply S-Frame sparse pixel changes for frames 1..frame_count-1
    for (uint16_t f = 1; f < gop.frame_count; ++f) {
        uint32_t sz = 0;
        if (gop_archive.size() - cursor < sizeof(uint32_t)) throw std::runtime_error("Invalid VideoGopArchive: truncated");
        std::memcpy(&sz, gop_archive.data() + cursor, sizeof(uint32_t));
        cursor += sizeof(uint32_t);
        if (sz > gop_archive.size() - cursor) throw std::runtime_error("Invalid VideoGopArchive: truncated");

        std::vector<uint8_t> raw_changes = igdc::decompress(gop_archive.subspan(cursor, sz));
        cursor += sz;

        const size_t count = raw_changes.size() / sizeof(ChangedPixelDelta);
        const auto* deltas = reinterpret_cast<const ChangedPixelDelta*>(raw_changes.data());

        uint8_t* cy = cur_yuv.data();
        uint8_t* cu = cur_yuv.data() + pixels;
        uint8_t* cv = cur_yuv.data() + (2 * pixels);

        for (size_t i = 0; i < count; ++i) {
            const uint32_t p = deltas[i].pixel_index;
            if (p >= pixels) throw std::runtime_error("Invalid VideoGopArchive: pixel index");
            cy[p] = static_cast<uint8_t>(cy[p] + deltas[i].dy);
            cu[p] = static_cast<uint8_t>(cu[p] + deltas[i].du);
            cv[p] = static_cast<uint8_t>(cv[p] + deltas[i].dv);
        }

        frames.push_back(inverse_video4k_transform(cur_yuv));
    }

    return frames;
}

} // namespace igdc
