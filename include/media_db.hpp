#pragma once

#include "igdc.hpp"
#include "sparse_bit_table.hpp"
#include "triangle_codec.hpp"
#include "tetra_codec.hpp"
#include "video_gop_codec.hpp"
#include "db_serializer.hpp"
#include "media_search.hpp"
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace igdc {

enum class MediaKind : uint8_t { Image2D = 1, Video2D = 2, Scene3D = 3, Scene4D = 4 };
struct Dimensions4D { uint32_t width = 1, height = 1, depth = 1, frames = 1, channels = 3; };
struct ClipBox4D { uint32_t x0 = 0, x1 = 1, y0 = 0, y1 = 1, z0 = 0, z1 = 1, t0 = 0, t1 = 1; };

struct MediaRecord {
    uint64_t id = 0;
    std::string label;
    MediaKind kind = MediaKind::Image2D;
    Dimensions4D dims{};
    std::vector<SparseBitTable> bit_tables;
    std::vector<uint8_t> lossless_video_gop;
    TriangleImageArchive index_2d;
    TetraSceneArchive index_3d4d;
};

struct SearchHit {
    uint64_t id = 0;
    std::string label;
    MediaKind kind;
    Dimensions4D dims;
    uint32_t matched_frame_offset = 0;
    double score = 0.0;
};

class MultimodalDB {
public:
    uint64_t insert(std::string label, MediaKind kind, Dimensions4D dims,
                    std::span<const uint8_t> raw_data, float lossy_ratio = 25.0f) {
        const uint64_t expected = uint64_t(dims.width) * dims.height * dims.depth * dims.frames * dims.channels;
        if (raw_data.size() != expected) throw std::invalid_argument("Tensor size mismatch");

        MediaRecord rec{next_id_++, std::move(label), kind, dims, {}, {}, {}, {}};
        if (kind == MediaKind::Video2D && dims.channels == 3) {
            const size_t fbytes = size_t(dims.width) * dims.height * 3;
            const uint32_t gframes = std::min<uint32_t>(180, dims.frames);
            std::vector<std::vector<uint8_t>> frames(gframes);
            rec.index_2d = {dims.width, dims.height, static_cast<uint16_t>(gframes), {}};
            for (uint32_t f = 0; f < gframes; ++f) {
                frames[f].assign(raw_data.begin() + f * fbytes, raw_data.begin() + (f + 1) * fbytes);
                auto f_tris = encode_lossy_triangles(frames[f], dims.width, dims.height, lossy_ratio);
                for (auto& tri : f_tris.triangles) {
                    tri.start_frame = static_cast<uint16_t>(f);
                    tri.end_frame = static_cast<uint16_t>(f);
                    rec.index_2d.triangles.push_back(tri);
                }
            }
            rec.lossless_video_gop = compress_video_gop_lossless(frames, dims.width, dims.height, 60);
        } else {
            rec.bit_tables.reserve(8);
            for (uint32_t b = 0; b < 8; ++b) rec.bit_tables.emplace_back(16);
            for (uint32_t pk = 0; pk < raw_data.size(); ++pk) {
                for (uint32_t b = 0; b < 8; ++b) rec.bit_tables[b].write(pk, (raw_data[pk] >> b) & 1U);
            }
            if (kind == MediaKind::Image2D && dims.channels == 3) {
                rec.index_2d = encode_lossy_triangles(raw_data, dims.width, dims.height, lossy_ratio);
            } else if ((kind == MediaKind::Scene3D || kind == MediaKind::Scene4D) && dims.channels == 4) {
                const size_t vbytes = size_t(dims.width) * dims.height * dims.depth * 4;
                std::vector<std::vector<uint8_t>> vols(dims.frames);
                for (uint32_t f = 0; f < dims.frames; ++f) {
                    vols[f].assign(raw_data.begin() + f * vbytes, raw_data.begin() + (f + 1) * vbytes);
                }
                rec.index_3d4d = encode_lossy_4d_tetras(vols, dims.width, dims.height, dims.depth, lossy_ratio);
            }
        }
        records_.push_back(std::move(rec));
        return records_.back().id;
    }

    std::vector<SearchHit> search_2d(const TriangleImageArchive& query_clip,
                                     bool target_videos_only = false, size_t max_results = 10) const {
        std::vector<SearchHit> hits;
        for (const auto& rec : records_) {
            if (rec.kind != MediaKind::Image2D && rec.kind != MediaKind::Video2D) continue;
            if (target_videos_only && rec.kind != MediaKind::Video2D) continue;
            const auto [best_t, best_score] = search_detail::best_2d_window_match(query_clip, rec.index_2d);
            hits.push_back({rec.id, rec.label, rec.kind, rec.dims, best_t, best_score});
        }
        std::sort(hits.begin(), hits.end(), [](const auto& a, const auto& b) { return a.score > b.score; });
        if (hits.size() > max_results) hits.resize(max_results);
        return hits;
    }

    std::vector<SearchHit> search_3d4d(const TetraSceneArchive& query_clip, size_t max_results = 10) const {
        std::vector<SearchHit> hits;
        for (const auto& rec : records_) {
            if (rec.kind != MediaKind::Scene3D && rec.kind != MediaKind::Scene4D) continue;
            const auto [best_t, best_score] = search_detail::best_3d4d_window_match(query_clip, rec.index_3d4d);
            hits.push_back({rec.id, rec.label, rec.kind, rec.dims, best_t, best_score});
        }
        std::sort(hits.begin(), hits.end(), [](const auto& a, const auto& b) { return a.score > b.score; });
        if (hits.size() > max_results) hits.resize(max_results);
        return hits;
    }

    std::vector<uint8_t> extract_clip_igdc(uint64_t id, ClipBox4D box) const {
        const MediaRecord* t = nullptr;
        for (const auto& r : records_) if (r.id == id) { t = &r; break; }
        if (!t) throw std::runtime_error("Record ID not found");
        const auto& d = t->dims;
        if (box.x0 >= box.x1 || box.x1 > d.width || box.y0 >= box.y1 || box.y1 > d.height ||
            box.z0 >= box.z1 || box.z1 > d.depth || box.t0 >= box.t1 || box.t1 > d.frames) {
            throw std::out_of_range("ClipBox4D out of bounds");
        }
        std::vector<uint8_t> clip;
        if (t->kind == MediaKind::Video2D && !t->lossless_video_gop.empty()) {
            auto frames = decompress_video_gop_lossless(t->lossless_video_gop);
            const size_t sy = size_t(d.width) * d.channels;
            for (uint32_t f = box.t0; f < box.t1; ++f) {
                for (uint32_t y = box.y0; y < box.y1; ++y) {
                    const size_t off = y * sy + box.x0 * d.channels;
                    const size_t len = size_t(box.x1 - box.x0) * d.channels;
                    clip.insert(clip.end(), frames[f].begin() + off, frames[f].begin() + off + len);
                }
            }
            return igdc::compress(clip, StreamType::Video4K);
        }
        const size_t sx = d.channels, sy = size_t(d.width) * sx, sz = size_t(d.height) * sy, st = size_t(d.depth) * sz;
        for (uint32_t f = box.t0; f < box.t1; ++f) {
            for (uint32_t z = box.z0; z < box.z1; ++z) {
                for (uint32_t y = box.y0; y < box.y1; ++y) {
                    const size_t start = f * st + z * sz + y * sy + box.x0 * sx;
                    const size_t len = size_t(box.x1 - box.x0) * sx;
                    for (size_t i = 0; i < len; ++i) {
                        uint8_t val = 0;
                        for (uint32_t b = 0; b < 8; ++b) val |= uint8_t(t->bit_tables[b].read(uint32_t(start + i)) << b);
                        clip.push_back(val);
                    }
                }
            }
        }
        return igdc::compress(clip, t->kind == MediaKind::Image2D ? StreamType::Video4K : StreamType::GenericBinary);
    }

    void save_db(const std::string& path) const {
        std::ofstream out(path, std::ios::binary);
        if (!out) throw std::runtime_error("Cannot write .bdb: " + path);
        out.write("BDB1", 4);
        db_io::write_pod(out, next_id_);
        db_io::write_pod(out, static_cast<uint32_t>(records_.size()));
        for (const auto& rec : records_) {
            db_io::write_pod(out, rec.id);
            db_io::write_pod(out, static_cast<uint32_t>(rec.label.size()));
            out.write(rec.label.data(), rec.label.size());
            db_io::write_pod(out, rec.kind);
            db_io::write_pod(out, rec.dims);
            db_io::write_pod(out, static_cast<uint8_t>(rec.bit_tables.size()));
            for (const auto& tbl : rec.bit_tables) db_io::write_blob(out, tbl.export_table_igdc());
            db_io::write_blob(out, rec.lossless_video_gop);
            db_io::write_tri_archive(out, rec.index_2d);
            db_io::write_tetra_archive(out, rec.index_3d4d);
        }
    }

    void load_db(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("Cannot read .bdb: " + path);
        char magic[4]{};
        if (!in.read(magic, 4) || std::memcmp(magic, "BDB1", 4) != 0) throw std::runtime_error("Bad .bdb magic");
        next_id_ = db_io::read_pod<uint64_t>(in);
        const uint32_t count = db_io::read_pod<uint32_t>(in);
        records_.clear();
        records_.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            MediaRecord rec;
            rec.id = db_io::read_pod<uint64_t>(in);
            const uint32_t lsz = db_io::read_pod<uint32_t>(in);
            rec.label.resize(lsz);
            if (lsz > 0) in.read(rec.label.data(), lsz);
            rec.kind = db_io::read_pod<MediaKind>(in);
            rec.dims = db_io::read_pod<Dimensions4D>(in);
            const uint8_t tcount = db_io::read_pod<uint8_t>(in);
            rec.bit_tables.reserve(tcount);
            for (uint8_t b = 0; b < tcount; ++b) rec.bit_tables.push_back(SparseBitTable::import_table_igdc(db_io::read_blob(in)));
            rec.lossless_video_gop = db_io::read_blob(in);
            rec.index_2d = db_io::read_tri_archive(in);
            rec.index_3d4d = db_io::read_tetra_archive(in);
            records_.push_back(std::move(rec));
        }
    }

    const MediaRecord& get_record(size_t idx) const { return records_.at(idx); }
    size_t size() const { return records_.size(); }

    private:
        uint64_t next_id_ = 1;
    std::vector records_;
};
} // namespace igdc   
