#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace igdc {

// Regular 4-point tetrahedron (all 6 edges equal length) in center-origin [-1, 1]^3
struct RegularTetrahedron3D {
    float tx = 0.0f, ty = 0.0f, tz = 0.0f; // Center-origin 3D translation
    float rx = 0.0f, ry = 0.0f, rz = 0.0f; // 3D rotation angles (radians)
    float scale = 1.0f;                    // Halves volume when scale *= cbrt(0.5)
    uint8_t r = 0, g = 0, b = 0, a = 255;  // Solid RGBA color/density
    uint16_t start_frame = 0;              // 4D temporal start frame
    uint16_t end_frame = 0;                // 4D temporal end frame (inclusive)
};

struct TetraSceneArchive {
    uint32_t orig_x = 0, orig_y = 0, orig_z = 0;
    uint16_t frame_count = 1;
    std::vector<RegularTetrahedron3D> tetras;
};

namespace detail3d {

struct Vec3 { float x, y, z; };

inline Vec3 sub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

// Compute 4 world vertices of the regular tetrahedron
inline void get_tetra_vertices(const RegularTetrahedron3D& t, Vec3 out[4]) {
    // Exact regular tetrahedron centered at (0,0,0) with all 6 edges equal (length = 2*sqrt(2))
    constexpr Vec3 local[4] = {
        { 1.0f,  1.0f,  1.0f},
        { 1.0f, -1.0f, -1.0f},
        {-1.0f,  1.0f, -1.0f},
        {-1.0f, -1.0f,  1.0f}
    };
    const float cx = std::cos(t.rx), sx = std::sin(t.rx);
    const float cy = std::cos(t.ry), sy = std::sin(t.ry);
    const float cz = std::cos(t.rz), sz = std::sin(t.rz);

    for (int i = 0; i < 4; ++i) {
        float x = local[i].x * t.scale;
        float y = local[i].y * t.scale;
        float z = local[i].z * t.scale;

        // Rotate X -> Y -> Z
        float y1 = y * cx - z * sx, z1 = y * sx + z * cx;
        float x2 = x * cy + z1 * sy, z2 = -x * sy + z1 * cy;
        float x3 = x2 * cz - y1 * sz, y3 = x2 * sz + y1 * cz;

        out[i] = {t.tx + x3, t.ty + y3, t.tz + z2};
    }
}

inline bool same_side(Vec3 v1, Vec3 v2, Vec3 v3, Vec3 v4, Vec3 p) {
    const Vec3 normal = cross(sub(v2, v1), sub(v3, v1));
    const float dot_v4 = dot(normal, sub(v4, v1));
    const float dot_p  = dot(normal, sub(p, v1));
    return (dot_v4 >= 0.0f && dot_p >= 0.0f) || (dot_v4 <= 0.0f && dot_p <= 0.0f);
}

inline bool point_in_tetra(const Vec3 v[4], Vec3 p) {
    return same_side(v[0], v[1], v[2], v[3], p) &&
           same_side(v[1], v[2], v[3], v[0], p) &&
           same_side(v[2], v[3], v[0], v[1], p) &&
           same_side(v[3], v[0], v[1], v[2], p);
}

} // namespace detail3d

// Encode a 3D RGBA voxel frame (or sequence of 3D frames for 4D) into regular tetrahedra.
// Halves volume every pass (scale *= cbrt(0.5)) up to target_ratio.
inline TetraSceneArchive encode_lossy_4d_tetras(const std::vector<std::vector<uint8_t>>& rgba_volumes,
                                                uint32_t dim_x, uint32_t dim_y, uint32_t dim_z,
                                                float target_ratio = 25.0f) {
    const uint16_t frames = static_cast<uint16_t>(rgba_volumes.size());
    TetraSceneArchive out{dim_x, dim_y, dim_z, frames, {}};
    if (frames == 0 || dim_x == 0 || dim_y == 0 || dim_z == 0) return out;

    const size_t voxels = size_t(dim_x) * dim_y * dim_z;
    const size_t raw_bytes = voxels * 4 * frames;
    const size_t budget = std::max<size_t>(sizeof(RegularTetrahedron3D) * 4,
                                           size_t(raw_bytes / std::max(1.0f, target_ratio)));
    const size_t max_tetras = budget / sizeof(RegularTetrahedron3D);

    std::vector<std::vector<uint8_t>> canvas(frames, std::vector<uint8_t>(voxels * 4, 0));
    const float ix = 2.0f / float(dim_x);
    const float iy = 2.0f / float(dim_y);
    const float iz = 2.0f / float(dim_z);

    float scale = 0.85f;
    constexpr float kInvCbrt2 = 0.79370053f; // Halves 3D volume every pass

    while (out.tetras.size() < max_tetras && scale >= 0.08f) {
        const float step = std::max(0.25f, scale * 0.9f);
        for (uint16_t f = 0; f < frames && out.tetras.size() < max_tetras; ++f) {
            const auto& vol = rgba_volumes[f];
            for (float tz = -0.8f; tz <= 0.8f && out.tetras.size() < max_tetras; tz += step) {
                for (float ty = -0.8f; ty <= 0.8f && out.tetras.size() < max_tetras; ty += step) {
                    for (float tx = -0.8f; tx <= 0.8f && out.tetras.size() < max_tetras; tx += step) {
                        RegularTetrahedron3D cand{tx, ty, tz, 0.0f, 0.0f, 0.0f, scale, 0, 0, 0, 0, f, f};
                        detail3d::Vec3 v[4];
                        detail3d::get_tetra_vertices(cand, v);

                        uint64_t sr = 0, sg = 0, sb = 0, sa = 0, cnt = 0;
                        for (uint32_t z = 0; z < dim_z; ++z) {
                            const float nz = float(z) * iz - 1.0f;
                            for (uint32_t y = 0; y < dim_y; ++y) {
                                const float ny = float(y) * iy - 1.0f;
                                for (uint32_t x = 0; x < dim_x; ++x) {
                                    const float nx = float(x) * ix - 1.0f;
                                    if (detail3d::point_in_tetra(v, {nx, ny, nz})) {
                                        const size_t i = ((size_t(z) * dim_y + y) * dim_x + x) * 4;
                                        sr += vol[i]; sg += vol[i+1]; sb += vol[i+2]; sa += vol[i+3];
                                        ++cnt;
                                    }
                                }
                            }
                        }
                        if (cnt == 0) continue;
                        cand.r = uint8_t(sr / cnt); cand.g = uint8_t(sg / cnt);
                        cand.b = uint8_t(sb / cnt); cand.a = uint8_t(sa / cnt);

                        int64_t gain = 0;
                        for (uint32_t z = 0; z < dim_z; ++z) {
                            const float nz = float(z) * iz - 1.0f;
                            for (uint32_t y = 0; y < dim_y; ++y) {
                                const float ny = float(y) * iy - 1.0f;
                                for (uint32_t x = 0; x < dim_x; ++x) {
                                    const float nx = float(x) * ix - 1.0f;
                                    if (detail3d::point_in_tetra(v, {nx, ny, nz})) {
                                        const size_t i = ((size_t(z) * dim_y + y) * dim_x + x) * 4;
                                        const int oe = std::abs(int(vol[i]) - int(canvas[f][i])) +
                                                       std::abs(int(vol[i+1]) - int(canvas[f][i+1])) +
                                                       std::abs(int(vol[i+2]) - int(canvas[f][i+2])) +
                                                       std::abs(int(vol[i+3]) - int(canvas[f][i+3]));
                                        const int ne = std::abs(int(vol[i]) - int(cand.r)) +
                                                       std::abs(int(vol[i+1]) - int(cand.g)) +
                                                       std::abs(int(vol[i+2]) - int(cand.b)) +
                                                       std::abs(int(vol[i+3]) - int(cand.a));
                                        gain += (oe - ne);
                                    }
                                }
                            }
                        }

                        if (gain > 0) {
                            for (uint32_t z = 0; z < dim_z; ++z) {
                                const float nz = float(z) * iz - 1.0f;
                                for (uint32_t y = 0; y < dim_y; ++y) {
                                    const float ny = float(y) * iy - 1.0f;
                                    for (uint32_t x = 0; x < dim_x; ++x) {
                                        const float nx = float(x) * ix - 1.0f;
                                        if (detail3d::point_in_tetra(v, {nx, ny, nz})) {
                                            const size_t i = ((size_t(z) * dim_y + y) * dim_x + x) * 4;
                                            canvas[f][i] = cand.r; canvas[f][i+1] = cand.g;
                                            canvas[f][i+2] = cand.b; canvas[f][i+3] = cand.a;
                                        }
                                    }
                                }
                            }
                            out.tetras.push_back(cand);
                        }
                    }
                }
            }
        }
        scale *= kInvCbrt2; // Halve volume for next pass
    }
    return out;
}

// Geometric 3D/4D Search Index Score (0.0 to 1.0)
inline double compare_tetra_indices(const TetraSceneArchive& q,
                                    const TetraSceneArchive& c,
                                    size_t top_k = 16) {
    const size_t n = std::min({top_k, q.tetras.size(), c.tetras.size()});
    if (n == 0) return 0.0;
    double sim = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const auto& a = q.tetras[i];
        const auto& b = c.tetras[i];
        const double dp = std::sqrt((a.tx-b.tx)*(a.tx-b.tx) + (a.ty-b.ty)*(a.ty-b.ty) + (a.tz-b.tz)*(a.tz-b.tz)) * 0.35;
        const double ds = std::abs(a.scale - b.scale);
        const double dc = (std::abs(int(a.r)-int(b.r)) + std::abs(int(a.g)-int(b.g)) +
                           std::abs(int(a.b)-int(b.b)) + std::abs(int(a.a)-int(b.a))) / 1020.0;
        sim += 1.0 - std::min(1.0, (dp + ds + dc) / 3.0);
    }
    return sim / double(n);
}

} // namespace igdc
