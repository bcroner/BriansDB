#pragma once

#include "igdc.hpp"
#include "sparse_bit_table.hpp"
#include "triangle_codec.hpp"
#include "tetra_codec.hpp"
#include "video_gop_codec.hpp"
#include <algorithm>
#include <bit>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace igdc {

enum class MediaKind : uint8_t {
    Image2D = 1,
    Video2D = 2,
    Scene3D = 3,
    Scene4D = 4
};

struct Dimensions4D {
    uint32_t width    = 1;
    uint32_t height   = 1;
    uint32_t depth    = 1;
    uint32_t frames   = 1;
    uint32_t channels = 3;
};

struct ClipBox4D {
    uint32_t x0 = 0, x1 = 1;
    uint32_t y0 = 0, y1 = 1;
    uint32_t z0 = 0, z1 = 1;
    uint32_t t0 = 0, t1 = 1;
};

struct MediaRecord {
    uint64_t id = 0;
    std::string label;
    MediaKind kind = MediaKind::Image2D;
    Dimensions4D dims{};

    // Lossless storage: 1-bit SparseBitTables (Images/3D/4D) or 180-frame YUV I+S GOP (Video)
    std::vector<SparseBitTable> bit_tables;
    std::vector<uint8_t> lossless_video_gop;

    // Lossy + Resolution-Independent Geometric Search Index
    TriangleImageArchive index_2d;
    TetraSceneArchive index_3d4d;
};

struct SearchQuery {
    bool filter_kind = false;
    MediaKind kind = MediaKind::Image2D;
    std::string tag_substring;
    bool use_geometric_search = false;
    TriangleImageArchive query_2d;
    TetraSceneArchive query_3d4d;
    size_t max_results = 10;
};

struct SearchHit {
    uint64_t id = 0;
    std::string label;
    MediaKind kind;
    Dimensions4D dims;
    double score = 0.0;
};

class MultimodalDB {
public:
    uint64_t insert(std::string label,
                    MediaKind kind,
                    Dimensions4D dims,
                    std::span<const uint8_t> raw_data,
                    float lossy_target_ratio = 25.0f) {
        const uint64_t expected_bytes = static_cast<uint64_t>(dims.width) * dims.height *
                                        dims.depth * dims.frames * dims.channels;
        if (raw_data.size() != expected_bytes) {
            throw std::invalid_argument("Raw tensor size does not match 4D dimensions");
        }

        MediaRecord rec;
        rec.id = next_id_++;
        rec.label = std::move(label);
        rec.kind = kind;
        rec.dims = dims;

        if (kind == MediaKind::Video2D && dims.channels == 3) {
            // Split into frames (up to 180-frame 3s @ 60fps GOP) for lossless YUV I+S encoding
            const size_t frame_bytes = static_cast<size_t>(dims.width) * dims.height * 3;
            const uint32_t gop_frames = std::min<uint32_t>(180, dims.frames);
            std::vector<std::vector<uint8_t>> frames(gop_frames);
            for (uint32_t f = 0; f < gop_frames; ++f) {
                const size_t off = static_cast<size_t>(f) * frame_bytes;
                frames[f].assign(raw_data.begin() + off, raw_data.begin() + off + frame_bytes);
            }
            rec.lossless_video_gop = compress_video_gop_lossless(frames, dims.width, dims.height, 60);
            rec.index_2d = encode_lossy_triangles(frames[0], dims.width, dims.height, lossy_target_ratio);
            rec.index_2d.frame_count = static_cast<uint16_t>(gop_frames);
        } else {
            // Populate 8 1-bit SparseBitTables (0s low, 1s high)
            rec.bit_tables.reserve(8);
            for (uint32_t b = 0; b < 8; ++b) rec.bit_tables.emplace_back(16);
            for (uint32_t pk = 0; pk < raw_data.size(); ++pk) {
                const uint8_t val = raw_data[pk];
                for (uint32_t b = 0; b < 8; ++b) {
                    rec.bit_tables[b].write(pk, (val >> b) & 1U);
                }
            }

            if (kind == MediaKind::Image2D && dims.channels == 3) {
                rec.index_2d = encode_lossy_triangles(raw_data, dims.width, dims.height, lossy_target_ratio);
            } else if ((kind == MediaKind::Scene3D || kind == MediaKind::Scene4D) && dims.channels == 4) {
                const size_t vol_bytes = static_cast<size_t>(dims.width) * dims.height * dims.depth * 4;
                std::vector<std::vector<uint8_t>> vols(dims.frames);
                for (uint32_t f = 0; f < dims.frames; ++f) {
                    const size_t off = static_cast<size_t>(f) * vol_bytes;
                    vols[f].assign(raw_data.begin() + off, raw_data.begin() + off + vol_bytes);
                }
                rec.index_3d4d = encode_lossy_4d_tetras(vols, dims.width, dims.height, dims.depth, lossy_target_ratio);
            }
        }

        records_.push_back(std::move(rec));
        return records_.back().id;
    }

    std::vector<SearchHit> search(const SearchQuery& query) const {
        std::vector<SearchHit> hits;
        for (const auto& rec : records_) {
            if (query.filter_kind && rec.kind != query.kind) continue;
            if (!query.tag_substring.empty() &&
                rec.label.find(query.tag_substring) == std::string::npos) {
                continue;
            }

            double score = 1.0;
            if (query.use_geometric_search) {
                if (rec.kind == MediaKind::Image2D || rec.kind == MediaKind::Video2D) {
                    score = compare_triangle_indices(query.query_2d, rec.index_2d);
                } else {
                    score = compare_tetra_indices(query.query_3d4d, rec.index_3d4d);
                }
            }
            hits.push_back(SearchHit{rec.id, rec.label, rec.kind, rec.dims, score});
        }

        std::sort(hits.begin(), hits.end(), [](const SearchHit& a, const SearchHit& b) {
            return a.score > b.score;
        });
        if (hits.size() > query.max_results) hits.resize(query.max_results);
        return hits;
    }

    std::vector<uint8_t> extract_clip_igdc(uint64_t record_id,
                                           ClipBox4D box,
                                           Dimensions4D* out_clip_dims = nullptr) const {
        const MediaRecord* target = nullptr;
        for (const auto& rec : records_) {
            if (rec.id == record_id) { target = &rec; break; }
        }
        if (!target) throw std::runtime_error("MediaRecord ID not found in BriansDB");

        const auto& d = target->dims;
        if (box.x0 >= box.x1 || box.x1 > d.width ||
            box.y0 >= box.y1 || box.y1 > d.height ||
            box.z0 >= box.z1 || box.z1 > d.depth ||
            box.t0 >= box.t1 || box.t1 > d.frames) {
            throw std::out_of_range("ClipBox4D exceeds stored tensor bounds");
        }

        Dimensions4D cdims{box.x1 - box.x0, box.y1 - box.y0, box.z1 - box.z0, box.t1 - box.t0, d.channels};
        if (out_clip_dims) *out_clip_dims = cdims;

        std::vector<uint8_t> clip_raw;
        clip_raw.reserve(size_t(cdims.width) * cdims.height * cdims.depth * cdims.frames * cdims.channels);

        if (target->kind == MediaKind::Video2D && !target->lossless_video_gop.empty()) {
            auto frames = decompress_video_gop_lossless(target->lossless_video_gop);
            const size_t stride_y = size_t(d.width) * d.channels;
            for (uint32_t t = box.t0; t < box.t1; ++t) {
                for (uint32_t y = box.y0; y < box.y1; ++y) {
                    const size_t off = y * stride_y + box.x0 * d.channels;
                    const size_t len = size_t(cdims.width) * d.channels;
                    clip_raw.insert(clip_raw.end(), frames[t].begin() + off, frames[t].begin() + off + len);
                }
            }
            return igdc::compress(clip_raw, StreamType::Video4K);
        }

        const size_t stride_x = d.channels;
        const size_t stride_y = size_t(d.width) * stride_x;
        const size_t stride_z = size_t(d.height) * stride_y;
        const size_t stride_t = size_t(d.depth) * stride_z;

        for (uint32_t t = box.t0; t < box.t1; ++t) {
            for (uint32_t z = box.z0; z < box.z1; ++z) {
                for (uint32_t y = box.y0; y < box.y1; ++y) {
                    const size_t row_start = t * stride_t + z * stride_z + y * stride_y + box.x0 * stride_x;
                    const size_t row_len = size_t(cdims.width) * stride_x;
                    for (size_t offset = 0; offset < row_len; ++offset) {
                        const uint32_t pk = static_cast<uint32_t>(row_start + offset);
                        uint8_t byte_val = 0;
                        for (uint32_t b = 0; b < 8; ++b) {
                            byte_val |= static_cast<uint8_t>(target->bit_tables[b].read(pk) << b);
                        }
                        clip_raw.push_back(byte_val);
                    }
                }
            }
        }

        const StreamType stype = (target->kind == MediaKind::Image2D) ? StreamType::Video4K : StreamType::GenericBinary;
        return igdc::compress(clip_raw, stype);
    }

    const MediaRecord& get_record(size_t idx) const { return records_.at(idx); }
    size_t size() const { return records_.size(); }

private:
    uint64_t next_id_ = 1;
    std::vector<MediaRecord> records_;
};

} // namespace igdc
