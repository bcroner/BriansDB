#pragma once

#include "igdc.hpp"
#include "shape_match.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace igdc {

struct RightTriangle45 {
    float tx = 0.0f;
    float ty = 0.0f;
    float rotation_rad = 0.0f;
    float scale = 1.0f;
    uint8_t r = 0, g = 0, b = 0;
    uint16_t start_frame = 0;
    uint16_t end_frame = 0;
};

struct TriangleImageArchive {
    uint32_t orig_width = 0;
    uint32_t orig_height = 0;
    uint16_t frame_count = 1;
    std::vector<RightTriangle45> triangles;
};

namespace detail {

struct Vec2 { float x, y; };

struct AABB2D {
    uint32_t x0, x1, y0, y1;
    bool valid;
};

inline void get_world_vertices(const RightTriangle45& tri, Vec2 out[3]) {
    constexpr Vec2 local[3] = {
        {-0.3333333f, -0.3333333f},
        { 0.6666667f, -0.3333333f},
        {-0.3333333f,  0.6666667f}
    };
    const float c = std::cos(tri.rotation_rad) * tri.scale;
    const float s = std::sin(tri.rotation_rad) * tri.scale;
    for (int i = 0; i < 3; ++i) {
        out[i].x = tri.tx + (local[i].x * c - local[i].y * s);
        out[i].y = tri.ty + (local[i].x * s + local[i].y * c);
    }
}

inline AABB2D compute_aabb_2d(const Vec2 v[3], uint32_t w, uint32_t h) {
    const float min_nx = std::min({v[0].x, v[1].x, v[2].x});
    const float max_nx = std::max({v[0].x, v[1].x, v[2].x});
    const float min_ny = std::min({v[0].y, v[1].y, v[2].y});
    const float max_ny = std::max({v[0].y, v[1].y, v[2].y});

    if (max_nx < -1.0f || min_nx > 1.0f || max_ny < -1.0f || min_ny > 1.0f) {
        return {0, 0, 0, 0, false};
    }

    const float hw = 0.5f * float(w);
    const float hh = 0.5f * float(h);

    const int ix0 = std::max(0, int(std::floor((min_nx + 1.0f) * hw)));
    const int ix1 = std::min(int(w) - 1, int(std::ceil((max_nx + 1.0f) * hw)));
    const int iy0 = std::max(0, int(std::floor((min_ny + 1.0f) * hh)));
    const int iy1 = std::min(int(h) - 1, int(std::ceil((max_ny + 1.0f) * hh)));

    if (ix0 > ix1 || iy0 > iy1) return {0, 0, 0, 0, false};
    return {uint32_t(ix0), uint32_t(ix1), uint32_t(iy0), uint32_t(iy1), true};
}

inline float edge_fn(const Vec2& a, const Vec2& b, float px, float py) {
    return (px - a.x) * (b.y - a.y) - (py - a.y) * (b.x - a.x);
}

inline bool point_in_triangle(const Vec2 v[3], float px, float py) {
    const float w0 = edge_fn(v[1], v[2], px, py);
    const float w1 = edge_fn(v[2], v[0], px, py);
    const float w2 = edge_fn(v[0], v[1], px, py);
    return (w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f) ||
           (w0 <= 0.0f && w1 <= 0.0f && w2 <= 0.0f);
}

} // namespace detail

inline TriangleImageArchive encode_lossy_triangles(std::span<const uint8_t> rgb,
                                                   uint32_t width,
                                                   uint32_t height,
                                                   float target_ratio = 20.0f) {
    TriangleImageArchive out{width, height, 1, {}};
    if (width == 0 || height == 0 || rgb.size() < size_t(width) * height * 3) return out;

    const size_t raw_bytes = size_t(width) * height * 3;
    const size_t budget = std::max<size_t>(sizeof(RightTriangle45) * 4,
                                           size_t(raw_bytes / std::max(1.0f, target_ratio)));
    const size_t max_tris = budget / sizeof(RightTriangle45);

    std::vector<uint8_t> canvas(raw_bytes, 128);
    const float inv_hw = 2.0f / float(width);
    const float inv_hh = 2.0f / float(height);
    float scale = 1.4f;
    constexpr float kAngles[4] = {0.0f, 0.78539816f, 1.5707963f, 2.3561945f};

    while (out.triangles.size() < max_tris && scale >= 0.03f) {
        const float step = std::max(0.08f, scale * 0.5f);
        for (float ty = -0.9f; ty <= 0.9f && out.triangles.size() < max_tris; ty += step) {
            for (float tx = -0.9f; tx <= 0.9f && out.triangles.size() < max_tris; tx += step) {
                RightTriangle45 best{};
                int64_t best_gain = 0;

                for (float ang : kAngles) {
                    RightTriangle45 cand{tx, ty, ang, scale, 0, 0, 0, 0, 0};
                    detail::Vec2 v[3];
                    detail::get_world_vertices(cand, v);
                    const auto box = detail::compute_aabb_2d(v, width, height);
                    if (!box.valid) continue;

                    uint64_t sr = 0, sg = 0, sb = 0, cnt = 0;
                    for (uint32_t y = box.y0; y <= box.y1; ++y) {
                        const float ny = float(y) * inv_hh - 1.0f;
                        for (uint32_t x = box.x0; x <= box.x1; ++x) {
                            const float nx = float(x) * inv_hw - 1.0f;
                            if (detail::point_in_triangle(v, nx, ny)) {
                                const size_t i = (size_t(y) * width + x) * 3;
                                sr += rgb[i]; sg += rgb[i + 1]; sb += rgb[i + 2];
                                ++cnt;
                            }
                        }
                    }
                    if (cnt == 0) continue;
                    cand.r = uint8_t(sr / cnt);
                    cand.g = uint8_t(sg / cnt);
                    cand.b = uint8_t(sb / cnt);

                    int64_t gain = 0;
                    for (uint32_t y = box.y0; y <= box.y1; ++y) {
                        const float ny = float(y) * inv_hh - 1.0f;
                        for (uint32_t x = box.x0; x <= box.x1; ++x) {
                            const float nx = float(x) * inv_hw - 1.0f;
                            if (detail::point_in_triangle(v, nx, ny)) {
                                const size_t i = (size_t(y) * width + x) * 3;
                                const int oe = std::abs(int(rgb[i]) - int(canvas[i])) +
                                               std::abs(int(rgb[i+1]) - int(canvas[i+1])) +
                                               std::abs(int(rgb[i+2]) - int(canvas[i+2]));
                                const int ne = std::abs(int(rgb[i]) - int(cand.r)) +
                                               std::abs(int(rgb[i+1]) - int(cand.g)) +
                                               std::abs(int(rgb[i+2]) - int(cand.b));
                                gain += (oe - ne);
                            }
                        }
                    }
                    if (gain > best_gain) { best_gain = gain; best = cand; }
                }

                if (best_gain > 0) {
                    detail::Vec2 v[3];
                    detail::get_world_vertices(best, v);
                    const auto box = detail::compute_aabb_2d(v, width, height);
                    for (uint32_t y = box.y0; y <= box.y1; ++y) {
                        const float ny = float(y) * inv_hh - 1.0f;
                        for (uint32_t x = box.x0; x <= box.x1; ++x) {
                            const float nx = float(x) * inv_hw - 1.0f;
                            if (detail::point_in_triangle(v, nx, ny)) {
                                const size_t i = (size_t(y) * width + x) * 3;
                                canvas[i] = best.r; canvas[i+1] = best.g; canvas[i+2] = best.b;
                            }
                        }
                    }
                    out.triangles.push_back(best);
                }
            }
        }
        scale *= 0.70710678f;
    }
    return out;
}

inline std::vector<uint8_t> render_lossy_triangles(const TriangleImageArchive& arch,
                                                   uint32_t w, uint32_t h, uint16_t frame = 0) {
    std::vector<uint8_t> canvas(size_t(w) * h * 3, 128);
    if (w == 0 || h == 0) return canvas;
    const float inv_hw = 2.0f / float(w);
    const float inv_hh = 2.0f / float(h);

    for (const auto& tri : arch.triangles) {
        if (frame < tri.start_frame || frame > tri.end_frame) continue;
        detail::Vec2 v[3];
        detail::get_world_vertices(tri, v);
        const auto box = detail::compute_aabb_2d(v, w, h);
        if (!box.valid) continue;

        for (uint32_t y = box.y0; y <= box.y1; ++y) {
            const float ny = float(y) * inv_hh - 1.0f;
            for (uint32_t x = box.x0; x <= box.x1; ++x) {
                const float nx = float(x) * inv_hw - 1.0f;
                if (detail::point_in_triangle(v, nx, ny)) {
                    const size_t i = (size_t(y) * w + x) * 3;
                    canvas[i] = tri.r; canvas[i+1] = tri.g; canvas[i+2] = tri.b;
                }
            }
        }
    }
    return canvas;
}

// Similarity of two triangle indexes in [0, 1], independent of shape order
// (see shape_match.hpp). Per-pair similarity is unchanged: position, scale and
// color differences, each roughly normalized to [0, 1].
inline double compare_triangle_indices(const TriangleImageArchive& q,
                                       const TriangleImageArchive& c,
                                       size_t top_k = 16) {
    auto key = [](const RightTriangle45& t) {
        return std::make_tuple(-t.scale, t.ty, t.tx, t.rotation_rad, t.r, t.g, t.b,
                               t.start_frame, t.end_frame);
    };
    auto sim = [](const RightTriangle45& a, const RightTriangle45& b) {
        const double dp = std::hypot(a.tx - b.tx, a.ty - b.ty) * 0.5;
        const double ds = std::abs(a.scale - b.scale);
        const double dc = (std::abs(int(a.r) - int(b.r)) +
                           std::abs(int(a.g) - int(b.g)) +
                           std::abs(int(a.b) - int(b.b))) / 765.0;
        return 1.0 - std::min(1.0, (dp + ds + dc) / 3.0);
    };
    return match_shapes(q.triangles, c.triangles, top_k, key, sim);
}

} // namespace igdc

