#pragma once

#include "triangle_codec.hpp"
#include "tetra_codec.hpp"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace igdc::search_detail {

inline std::pair<uint32_t, double> best_2d_window_match(const TriangleImageArchive& query_clip,
                                                        const TriangleImageArchive& target) {
    const uint16_t q_frames = std::max<uint16_t>(1, query_clip.frame_count);
    const uint16_t t_frames = std::max<uint16_t>(1, target.frame_count);
    const uint16_t max_offset = (t_frames >= q_frames) ? (t_frames - q_frames) : 0;

    double best_score = 0.0;
    uint32_t best_t = 0;

    for (uint16_t offset = 0; offset <= max_offset; ++offset) {
        double window_sum = 0.0;
        uint16_t compared = 0;
        for (uint16_t f = 0; f < q_frames && (offset + f) < t_frames; ++f) {
            TriangleImageArchive q_slice{query_clip.orig_width, query_clip.orig_height, 1, {}};
            for (const auto& t : query_clip.triangles) {
                if (f >= t.start_frame && f <= t.end_frame) q_slice.triangles.push_back(t);
            }
            TriangleImageArchive t_slice{target.orig_width, target.orig_height, 1, {}};
            for (const auto& t : target.triangles) {
                if ((offset + f) >= t.start_frame && (offset + f) <= t.end_frame) {
                    t_slice.triangles.push_back(t);
                }
            }
            window_sum += compare_triangle_indices(q_slice, t_slice, 16);
            ++compared;
        }
        const double avg = compared > 0 ? (window_sum / compared) : 0.0;
        if (avg > best_score) {
            best_score = avg;
            best_t = offset;
        }
    }
    return {best_t, best_score};
}

inline std::pair<uint32_t, double> best_3d4d_window_match(const TetraSceneArchive& query_clip,
                                                          const TetraSceneArchive& target) {
    const uint16_t q_frames = std::max<uint16_t>(1, query_clip.frame_count);
    const uint16_t t_frames = std::max<uint16_t>(1, target.frame_count);
    const uint16_t max_offset = (t_frames >= q_frames) ? (t_frames - q_frames) : 0;

    double best_score = 0.0;
    uint32_t best_t = 0;

    for (uint16_t offset = 0; offset <= max_offset; ++offset) {
        double window_sum = 0.0;
        uint16_t compared = 0;
        for (uint16_t f = 0; f < q_frames && (offset + f) < t_frames; ++f) {
            TetraSceneArchive q_slice{query_clip.orig_x, query_clip.orig_y, query_clip.orig_z, 1, {}};
            for (const auto& tet : query_clip.tetras) {
                if (f >= tet.start_frame && f <= tet.end_frame) q_slice.tetras.push_back(tet);
            }
            TetraSceneArchive t_slice{target.orig_x, target.orig_y, target.orig_z, 1, {}};
            for (const auto& tet : target.tetras) {
                if ((offset + f) >= tet.start_frame && (offset + f) <= tet.end_frame) {
                    t_slice.tetras.push_back(tet);
                }
            }
            window_sum += compare_tetra_indices(q_slice, t_slice, 16);
            ++compared;
        }
        const double avg = compared > 0 ? (window_sum / compared) : 0.0;
        if (avg > best_score) {
            best_score = avg;
            best_t = offset;
        }
    }
    return {best_t, best_score};
}

} // namespace igdc::search_detail
