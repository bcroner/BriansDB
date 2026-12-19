#pragma once

#include "tetra_math.hpp"
#include "shape_match.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace igdc {

struct TetraSceneArchive {
    uint32_t orig_x = 0, orig_y = 0, orig_z = 0;
    uint16_t frame_count = 1;
    std::vector<RegularTetrahedron3D> tetras;
};

inline TetraSceneArchive encode_lossy_4d_tetras(const std::vector<std::vector<uint8_t>>& vols,
                                                uint32_t dx, uint32_t dy, uint32_t dz,
                                                float target_ratio = 25.0f) {
    const uint16_t frames = static_cast<uint16_t>(vols.size());
    TetraSceneArchive out{dx, dy, dz, frames, {}};
    if (frames == 0 || dx == 0 || dy == 0 || dz == 0) return out;

    const size_t vox = size_t(dx) * dy * dz;
    const size_t budget = std::max<size_t>(sizeof(RegularTetrahedron3D) * 4,
                                           size_t((vox * 4 * frames) / std::max(1.0f, target_ratio)));
    const size_t max_tetras = budget / sizeof(RegularTetrahedron3D);
    // Split the budget evenly so every frame is indexed; otherwise frame 0
    // can consume the whole budget and later frames cannot be searched.
    const size_t per_frame = std::max<size_t>(1, max_tetras / frames);
    std::vector<size_t> used(frames, 0);
    auto frame_full = [&](uint16_t f) { return used[f] >= per_frame; };
    auto all_full = [&]() {
        for (uint16_t f = 0; f < frames; ++f) if (!frame_full(f)) return false;
        return true;
    };

    std::vector<std::vector<uint8_t>> canvas(frames, std::vector<uint8_t>(vox * 4, 0));
    const float ix = 2.0f / float(dx), iy = 2.0f / float(dy), iz = 2.0f / float(dz);
    float scale = 0.85f;

    while (!all_full() && scale >= 0.08f) {
        const float step = std::max(0.25f, scale * 0.9f);
        for (uint16_t f = 0; f < frames; ++f) {
            const auto& vol = vols[f];
            for (float tz = -0.8f; tz <= 0.8f && !frame_full(f); tz += step) {
                for (float ty = -0.8f; ty <= 0.8f && !frame_full(f); ty += step) {
                    for (float tx = -0.8f; tx <= 0.8f && !frame_full(f); tx += step) {
                        RegularTetrahedron3D c{tx, ty, tz, 0.0f, 0.0f, 0.0f, scale, 0, 0, 0, 0, f, f};
                        detail3d::Vec3 v[4];
                        detail3d::get_tetra_vertices(c, v);
                        const auto box = detail3d::compute_aabb_3d(v, dx, dy, dz);
                        if (!box.valid) continue;

                        uint64_t sr = 0, sg = 0, sb = 0, sa = 0, cnt = 0;
                        for (uint32_t z = box.z0; z <= box.z1; ++z) {
                            const float nz = float(z) * iz - 1.0f;
                            for (uint32_t y = box.y0; y <= box.y1; ++y) {
                                const float ny = float(y) * iy - 1.0f;
                                for (uint32_t x = box.x0; x <= box.x1; ++x) {
                                    if (detail3d::point_in_tetra(v, {float(x) * ix - 1.0f, ny, nz})) {
                                        const size_t i = ((size_t(z) * dy + y) * dx + x) * 4;
                                        sr += vol[i]; sg += vol[i+1]; sb += vol[i+2]; sa += vol[i+3];
                                        ++cnt;
                                    }
                                }
                            }
                        }
                        if (cnt == 0) continue;
                        c.r = uint8_t(sr / cnt); c.g = uint8_t(sg / cnt);
                        c.b = uint8_t(sb / cnt); c.a = uint8_t(sa / cnt);

                        int64_t gain = 0;
                        for (uint32_t z = box.z0; z <= box.z1; ++z) {
                            const float nz = float(z) * iz - 1.0f;
                            for (uint32_t y = box.y0; y <= box.y1; ++y) {
                                const float ny = float(y) * iy - 1.0f;
                                for (uint32_t x = box.x0; x <= box.x1; ++x) {
                                    if (detail3d::point_in_tetra(v, {float(x) * ix - 1.0f, ny, nz})) {
                                        const size_t i = ((size_t(z) * dy + y) * dx + x) * 4;
                                        const int oe = std::abs(int(vol[i]) - int(canvas[f][i])) +
                                                       std::abs(int(vol[i+1]) - int(canvas[f][i+1])) +
                                                       std::abs(int(vol[i+2]) - int(canvas[f][i+2])) +
                                                       std::abs(int(vol[i+3]) - int(canvas[f][i+3]));
                                        const int ne = std::abs(int(vol[i]) - int(c.r)) +
                                                       std::abs(int(vol[i+1]) - int(c.g)) +
                                                       std::abs(int(vol[i+2]) - int(c.b)) +
                                                       std::abs(int(vol[i+3]) - int(c.a));
                                        gain += (oe - ne);
                                    }
                                }
                            }
                        }

                        if (gain > 0) {
                            for (uint32_t z = box.z0; z <= box.z1; ++z) {
                                const float nz = float(z) * iz - 1.0f;
                                for (uint32_t y = box.y0; y <= box.y1; ++y) {
                                    const float ny = float(y) * iy - 1.0f;
                                    for (uint32_t x = box.x0; x <= box.x1; ++x) {
                                        if (detail3d::point_in_tetra(v, {float(x) * ix - 1.0f, ny, nz})) {
                                            const size_t i = ((size_t(z) * dy + y) * dx + x) * 4;
                                            canvas[f][i] = c.r; canvas[f][i+1] = c.g;
                                            canvas[f][i+2] = c.b; canvas[f][i+3] = c.a;
                                        }
                                    }
                                }
                            }
                            out.tetras.push_back(c);
                            ++used[f];
                        }
                    }
                }
            }
        }
        scale *= 0.79370053f;
    }
    return out;
}

// Similarity of two tetrahedron indexes in [0, 1], independent of shape order
// (see shape_match.hpp). Per-pair similarity is unchanged.
inline double compare_tetra_indices(const TetraSceneArchive& q,
                                    const TetraSceneArchive& c,
                                    size_t top_k = 16) {
    auto key = [](const RegularTetrahedron3D& t) {
        return std::make_tuple(-t.scale, t.tz, t.ty, t.tx, t.rx, t.ry, t.rz,
                               t.r, t.g, t.b, t.a, t.start_frame, t.end_frame);
    };
    auto sim = [](const RegularTetrahedron3D& a, const RegularTetrahedron3D& b) {
        const double dp = std::hypot(a.tx - b.tx, a.ty - b.ty, a.tz - b.tz) * 0.35;
        const double ds = std::abs(a.scale - b.scale);
        const double dc = (std::abs(int(a.r) - int(b.r)) + std::abs(int(a.g) - int(b.g)) +
                           std::abs(int(a.b) - int(b.b)) + std::abs(int(a.a) - int(b.a))) / 1020.0;
        return 1.0 - std::min(1.0, (dp + ds + dc) / 3.0);
    };
    return match_shapes(q.tetras, c.tetras, top_k, key, sim);
}

} // namespace igdc
