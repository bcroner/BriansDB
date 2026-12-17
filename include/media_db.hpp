#pragma once

#include "igdc.hpp"
#include "sparse_bit_table.hpp"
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

struct MediaSignature {
    uint64_t structural_hash = 0;
};

struct MediaRecord {
    uint64_t id = 0;
    std::string label;
    MediaKind kind = MediaKind::Image2D;
    Dimensions4D dims{};
    MediaSignature signature{};
    std::vector<SparseBitTable> bit_tables; // One 1-bit SparseBitTable per bit-plane
};

struct SearchQuery {
    bool filter_kind = false;
    MediaKind kind = MediaKind::Image2D;
    std::string tag_substring;
    bool use_similarity = false;
    MediaSignature target_sig{};
    size_t max_results = 10;
};

struct SearchHit {
    uint64_t id = 0;
    std::string label;
    MediaKind kind;
    Dimensions4D dims;
    double score = 0.0;
};

inline MediaSignature compute_signature(std::span<const uint8_t> raw) {
    MediaSignature sig{};
    if (raw.empty()) return sig;

    uint64_t sum = 0;
    for (uint8_t b : raw) sum += b;
    const uint8_t mean = static_cast<uint8_t>(sum / raw.size());

    const size_t step = std::max<size_t>(1, raw.size() / 64);
    for (uint32_t bit = 0; bit < 64; ++bit) {
        const size_t idx = std::min(raw.size() - 1, static_cast<size_t>(bit) * step);
        if (raw[idx] >= mean) {
            sig.structural_hash |= (1ULL << bit);
        }
    }
    return sig;
}

class MultimodalDB {
public:
    uint64_t insert(std::string label,
                    MediaKind kind,
                    Dimensions4D dims,
                    std::span<const uint8_t> raw_data) {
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
        rec.signature = compute_signature(raw_data);

        // Create 8 SparseBitTables (one 1-bit table per bit position 0..7)
        rec.bit_tables.reserve(8);
        for (uint32_t b = 0; b < 8; ++b) {
            rec.bit_tables.emplace_back(16);
        }

        // Populate every 1-bit table via Primary Key (byte offset)
        for (uint32_t pk = 0; pk < raw_data.size(); ++pk) {
            const uint8_t byte_val = raw_data[pk];
            for (uint32_t b = 0; b < 8; ++b) {
                rec.bit_tables[b].write(pk, (byte_val >> b) & 1U);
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
            if (query.use_similarity) {
                const uint32_t hamming = static_cast<uint32_t>(
                    std::popcount(rec.signature.structural_hash ^ query.target_sig.structural_hash));
                score = 1.0 - (static_cast<double>(hamming) / 64.0);
            }
            hits.push_back(SearchHit{rec.id, rec.label, rec.kind, rec.dims, score});
        }

        std::sort(hits.begin(), hits.end(), [](const SearchHit& a, const SearchHit& b) {
            return a.score > b.score;
        });

        if (hits.size() > query.max_results) {
            hits.resize(query.max_results);
        }
        return hits;
    }

    // Reconstruct a 2D/3D/4D clip directly from the 1-bit SparseBitTables and compress with IGDC
    std::vector<uint8_t> extract_clip_igdc(uint64_t record_id,
                                           ClipBox4D box,
                                           Dimensions4D* out_clip_dims = nullptr) const {
        const MediaRecord* target = nullptr;
        for (const auto& rec : records_) {
            if (rec.id == record_id) {
                target = &rec;
                break;
            }
        }
        if (!target) throw std::runtime_error("MediaRecord ID not found in BriansDB");

        const auto& d = target->dims;
        if (box.x0 >= box.x1 || box.x1 > d.width ||
            box.y0 >= box.y1 || box.y1 > d.height ||
            box.z0 >= box.z1 || box.z1 > d.depth ||
            box.t0 >= box.t1 || box.t1 > d.frames) {
            throw std::out_of_range("ClipBox4D exceeds stored tensor bounds");
        }

        Dimensions4D cdims{
            box.x1 - box.x0,
            box.y1 - box.y0,
            box.z1 - box.z0,
            box.t1 - box.t0,
            d.channels
        };
        if (out_clip_dims) *out_clip_dims = cdims;

        const size_t clip_bytes = static_cast<size_t>(cdims.width) * cdims.height *
                                  cdims.depth * cdims.frames * cdims.channels;
        std::vector<uint8_t> clip_raw;
        clip_raw.reserve(clip_bytes);

        const size_t stride_x = d.channels;
        const size_t stride_y = static_cast<size_t>(d.width) * stride_x;
        const size_t stride_z = static_cast<size_t>(d.height) * stride_y;
        const size_t stride_t = static_cast<size_t>(d.depth) * stride_z;

        for (uint32_t t = box.t0; t < box.t1; ++t) {
            for (uint32_t z = box.z0; z < box.z1; ++z) {
                for (uint32_t y = box.y0; y < box.y1; ++y) {
                    const size_t row_start = t * stride_t + z * stride_z + y * stride_y + box.x0 * stride_x;
                    const size_t row_len   = static_cast<size_t>(cdims.width) * stride_x;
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

        const StreamType stype = (target->kind == MediaKind::Image2D || target->kind == MediaKind::Video2D)
                               ? StreamType::Video4K
                               : StreamType::GenericBinary;
        return igdc::compress(clip_raw, stype);
    }

    size_t size() const { return records_.size(); }

private:
    uint64_t next_id_ = 1;
    std::vector<MediaRecord> records_;
};

} // namespace igdc
