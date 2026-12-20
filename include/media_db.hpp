#pragma once

#include "igdc.hpp"
#include "sparse_bit_table.hpp"
#include "triangle_codec.hpp"
#include "tetra_codec.hpp"
#include "video_gop_codec.hpp"
#include "video_lossless.hpp"
#include "volume_codec.hpp"
#include "live_codec.hpp"
#include "db_serializer.hpp"
#include "media_search.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace igdc {

enum class MediaKind : uint8_t { Image2D = 1, Video2D = 2, Scene3D = 3, Scene4D = 4 };
struct Dimensions4D { uint32_t width = 1, height = 1, depth = 1, frames = 1, channels = 3; };
struct ClipBox4D { uint32_t x0 = 0, x1 = 1, y0 = 0, y1 = 1, z0 = 0, z1 = 1, t0 = 0, t1 = 1; };

// How new records keep their lossless data (records already stored keep theirs):
//   Max       images and video: IGDC prediction + context-model coder ("IGDP", flag bit 1);
//             3D/4D scenes: volume codec ("IGDS", volume_codec.hpp). Default.
//   Live      every kind: live codec ("IGDK", live_codec.hpp), fast and integer-only.
//   Standard  video: "IGDP" with IGDC bit planes; images and scenes: sparse bit tables.
enum class StorageMode : uint8_t { Standard = 0, Max = 1, Live = 2 };

struct MediaRecord {
    uint64_t id = 0;
    std::string label;
    MediaKind kind = MediaKind::Image2D;
    Dimensions4D dims{};
    std::vector<SparseBitTable> bit_tables;
    // The lossless data as one stream, recognised by its first bytes: "IGDP"
    // (video_lossless.hpp, any kind stored as frames of width x height),
    // "IGDS" (volume_codec.hpp), "IGDK" (live_codec.hpp). Records saved by
    // older versions hold either bit_tables (images, scenes) or, for video,
    // the original GOP format (video_gop_codec.hpp, first 180 frames only).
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
    void set_storage_mode(StorageMode m) { mode_ = m; }
    StorageMode storage_mode() const { return mode_; }

    uint64_t insert(std::string label, MediaKind kind, Dimensions4D dims,
                    std::span<const uint8_t> raw, float ratio = 25.0f) {
        const uint64_t exp = uint64_t(dims.width) * dims.height * dims.depth * dims.frames * dims.channels;
        if (raw.size() != exp) throw std::invalid_argument("Tensor size mismatch");

        MediaRecord rec{next_id_++, std::move(label), kind, dims, {}, {}, {}, {}};
        if (kind == MediaKind::Video2D && dims.depth == 1) {
            if (dims.channels == 3) {
                // search index: triangles of the first 180 frames
                const size_t fb = size_t(dims.width) * dims.height * 3;
                const uint32_t gf = std::min<uint32_t>(180, dims.frames);
                rec.index_2d = {dims.width, dims.height, uint16_t(gf), {}};
                for (uint32_t f = 0; f < gf; ++f) {
                    auto ft = encode_lossy_triangles(raw.subspan(f * fb, fb), dims.width, dims.height, ratio);
                    for (auto& tri : ft.triangles) {
                        tri.start_frame = tri.end_frame = uint16_t(f);
                        rec.index_2d.triangles.push_back(tri);
                    }
                }
            }
            // lossless storage: every frame
            rec.lossless_video_gop =
                mode_ == StorageMode::Live
                    ? live::encode_volume(raw, dims.width, dims.height, 1, dims.frames, dims.channels)
                    : video::encode_interleaved(raw, dims.width, dims.height, dims.frames, dims.channels, true,
                                                mode_ == StorageMode::Max);
        } else if (mode_ != StorageMode::Standard) {
            if (mode_ == StorageMode::Live)
                rec.lossless_video_gop = live::encode_volume(raw, dims.width, dims.height, dims.depth, dims.frames, dims.channels);
            else if (kind == MediaKind::Image2D || dims.depth == 1)
                rec.lossless_video_gop = video::encode_interleaved(raw, dims.width, dims.height * dims.depth, dims.frames,
                                                                   dims.channels, true, true);
            else
                rec.lossless_video_gop = volume::encode(raw, dims.width, dims.height, dims.depth, dims.frames, dims.channels);
            add_search_index(rec, kind, dims, raw, ratio);
        } else {
            rec.bit_tables.reserve(8);
            for (uint32_t b = 0; b < 8; ++b) rec.bit_tables.emplace_back(16);
            for (uint32_t pk = 0; pk < raw.size(); ++pk)
                for (uint32_t b = 0; b < 8; ++b) rec.bit_tables[b].write(pk, (raw[pk] >> b) & 1U);

            add_search_index(rec, kind, dims, raw, ratio);
        }
        records_.push_back(std::move(rec));
        return records_.back().id;
    }

    std::vector<SearchHit> search_2d(const TriangleImageArchive& q, bool vids_only = false, size_t max_r = 10) const {
        std::vector<SearchHit> hits;
        for (const auto& r : records_) {
            if ((r.kind != MediaKind::Image2D && r.kind != MediaKind::Video2D) || (vids_only && r.kind != MediaKind::Video2D)) continue;
            const auto [bt, bs] = search_detail::best_2d_window_match(q, r.index_2d);
            hits.push_back({r.id, r.label, r.kind, r.dims, bt, bs});
        }
        std::sort(hits.begin(), hits.end(), [](const auto& a, const auto& b) { return a.score > b.score; });
        if (hits.size() > max_r) hits.resize(max_r);
        return hits;
    }

    std::vector<SearchHit> search_3d4d(const TetraSceneArchive& q, size_t max_r = 10) const {
        std::vector<SearchHit> hits;
        for (const auto& r : records_) {
            if (r.kind != MediaKind::Scene3D && r.kind != MediaKind::Scene4D) continue;
            const auto [bt, bs] = search_detail::best_3d4d_window_match(q, r.index_3d4d);
            hits.push_back({r.id, r.label, r.kind, r.dims, bt, bs});
        }
        std::sort(hits.begin(), hits.end(), [](const auto& a, const auto& b) { return a.score > b.score; });
        if (hits.size() > max_r) hits.resize(max_r);
        return hits;
    }

    // The whole record, decoded: frames, slices, rows, columns, channels interleaved.
    // Empty for records held as bit tables or in the old GOP format.
    static std::vector<uint8_t> decode_stream(const MediaRecord& r) {
        const auto& s = r.lossless_video_gop;
        const auto& d = r.dims;
        uint32_t w = 0, h = 0, dd = 1, nf = 0, ch = 0;
        std::vector<uint8_t> all;
        if (video::is_interleaved_stream(s)) all = video::decode_interleaved(s, w, h, nf, ch);
        else if (volume::is_volume_stream(s)) all = volume::decode(s, w, h, dd, nf, ch);
        else if (s.size() >= 24 && std::memcmp(s.data(), "IGDK", 4) == 0) all = live::decode_volume(s, w, h, dd, nf, ch);
        else return {};
        if (uint64_t(w) * h * dd != uint64_t(d.width) * d.height * d.depth || nf != d.frames || ch != d.channels)
            throw std::runtime_error("Record does not match its dimensions");
        return all;
    }

    std::vector<uint8_t> extract_clip_igdc(uint64_t id, ClipBox4D box) const {
        const MediaRecord* t = nullptr;
        for (const auto& r : records_) if (r.id == id) { t = &r; break; }
        if (!t) throw std::runtime_error("Record ID not found");
        const auto& d = t->dims;
        if (box.x0 >= box.x1 || box.x1 > d.width || box.y0 >= box.y1 || box.y1 > d.height ||
            box.z0 >= box.z1 || box.z1 > d.depth || box.t0 >= box.t1 || box.t1 > d.frames)
            throw std::out_of_range("ClipBox4D out of bounds");

        std::vector<uint8_t> clip;
        const std::vector<uint8_t> all = decode_stream(*t);
        if (!all.empty()) {
            const size_t sx = d.channels, sy = size_t(d.width) * sx, sz = size_t(d.height) * sy, st = size_t(d.depth) * sz;
            for (uint32_t f = box.t0; f < box.t1; ++f)
                for (uint32_t z = box.z0; z < box.z1; ++z)
                    for (uint32_t y = box.y0; y < box.y1; ++y) {
                        const size_t off = f * st + z * sz + y * sy + box.x0 * sx, len = size_t(box.x1 - box.x0) * sx;
                        clip.insert(clip.end(), all.begin() + std::ptrdiff_t(off), all.begin() + std::ptrdiff_t(off + len));
                    }
            const bool rgb_like = d.channels == 3 && (t->kind == MediaKind::Video2D || t->kind == MediaKind::Image2D);
            return igdc::compress(clip, rgb_like ? StreamType::Video4K : StreamType::GenericBinary);
        }
        if (t->kind == MediaKind::Video2D && !t->lossless_video_gop.empty()) {
            auto frames = decompress_video_gop_lossless(t->lossless_video_gop);
            if (box.t1 > frames.size())
                throw std::out_of_range("This older video record keeps only its first 180 frames");
            const size_t sy = size_t(d.width) * d.channels;
            for (uint32_t f = box.t0; f < box.t1; ++f)
                for (uint32_t y = box.y0; y < box.y1; ++y) {
                    const size_t off = y * sy + box.x0 * d.channels, len = size_t(box.x1 - box.x0) * d.channels;
                    clip.insert(clip.end(), frames[f].begin() + off, frames[f].begin() + off + len);
                }
            return igdc::compress(clip, StreamType::Video4K);
        }
        const size_t sx = d.channels, sy = size_t(d.width) * sx, sz = size_t(d.height) * sy, st = size_t(d.depth) * sz;
        for (uint32_t f = box.t0; f < box.t1; ++f)
            for (uint32_t z = box.z0; z < box.z1; ++z)
                for (uint32_t y = box.y0; y < box.y1; ++y) {
                    const size_t start = f * st + z * sz + y * sy + box.x0 * sx, len = size_t(box.x1 - box.x0) * sx;
                    for (size_t i = 0; i < len; ++i) {
                        uint8_t val = 0;
                        for (uint32_t b = 0; b < 8; ++b) val |= uint8_t(t->bit_tables[b].read(uint32_t(start + i)) << b);
                        clip.push_back(val);
                    }
                }
        return igdc::compress(clip, t->kind == MediaKind::Image2D ? StreamType::Video4K : StreamType::GenericBinary);
    }

    void save_db(const std::string& path) const {
        std::ofstream out(path, std::ios::binary);
        if (!out) throw std::runtime_error("Cannot write .bdb: " + path);
        out.write("BDB1", 4);
        db_io::write_pod(out, next_id_);
        db_io::write_pod(out, uint32_t(records_.size()));
        for (const auto& rec : records_) {
            db_io::write_pod(out, rec.id);
            db_io::write_pod(out, uint32_t(rec.label.size()));
            out.write(rec.label.data(), rec.label.size());
            db_io::write_pod(out, rec.kind);
            db_io::write_pod(out, rec.dims);
            db_io::write_pod(out, uint8_t(rec.bit_tables.size()));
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
    static void add_search_index(MediaRecord& rec, MediaKind kind, const Dimensions4D& dims, std::span<const uint8_t> raw,
                                 float ratio) {
        if (kind == MediaKind::Image2D && dims.channels == 3) {
            rec.index_2d = encode_lossy_triangles(raw, dims.width, dims.height, ratio);
        } else if ((kind == MediaKind::Scene3D || kind == MediaKind::Scene4D) && dims.channels == 4) {
            const size_t vb = size_t(dims.width) * dims.height * dims.depth * 4;
            std::vector<std::vector<uint8_t>> vols(dims.frames);
            for (uint32_t f = 0; f < dims.frames; ++f)
                vols[f].assign(raw.begin() + std::ptrdiff_t(f * vb), raw.begin() + std::ptrdiff_t((f + 1) * vb));
            rec.index_3d4d = encode_lossy_4d_tetras(vols, dims.width, dims.height, dims.depth, ratio);
        }
    }

    StorageMode mode_ = StorageMode::Max;
    uint64_t next_id_ = 1;
    std::vector<MediaRecord> records_;
};

} // namespace igdc
