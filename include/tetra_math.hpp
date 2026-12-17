#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace igdc {

struct RegularTetrahedron3D {
    float tx = 0.0f, ty = 0.0f, tz = 0.0f;
    float rx = 0.0f, ry = 0.0f, rz = 0.0f;
    float scale = 1.0f;
    uint8_t r = 0, g = 0, b = 0, a = 255;
    uint16_t start_frame = 0;
    uint16_t end_frame = 0;
};

namespace detail3d {

struct Vec3 { float x, y, z; };
struct AABB3D { uint32_t x0, x1, y0, y1, z0, z1; bool valid; };

inline Vec3 sub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

inline void get_tetra_vertices(const RegularTetrahedron3D& t, Vec3 out[4]) {
    constexpr Vec3 loc[4] = {
        {1.0f, 1.0f, 1.0f}, {1.0f, -1.0f, -1.0f},
        {-1.0f, 1.0f, -1.0f}, {-1.0f, -1.0f, 1.0f}
    };
    const float cx = std::cos(t.rx), sx = std::sin(t.rx);
    const float cy = std::cos(t.ry), sy = std::sin(t.ry);
    const float cz = std::cos(t.rz), sz = std::sin(t.rz);

    for (int i = 0; i < 4; ++i) {
        float x = loc[i].x * t.scale, y = loc[i].y * t.scale, z = loc[i].z * t.scale;
        float y1 = y * cx - z * sx, z1 = y * sx + z * cx;
        float x2 = x * cy + z1 * sy, z2 = -x * sy + z1 * cy;
        float x3 = x2 * cz - y1 * sz, y3 = x2 * sz + y1 * cz;
        out[i] = {t.tx + x3, t.ty + y3, t.tz + z2};
    }
}

inline AABB3D compute_aabb_3d(const Vec3 v[4], uint32_t dx, uint32_t dy, uint32_t dz) {
    const float min_nx = std::min({v[0].x, v[1].x, v[2].x, v[3].x});
    const float max_nx = std::max({v[0].x, v[1].x, v[2].x, v[3].x});
    const float min_ny = std::min({v[0].y, v[1].y, v[2].y, v[3].y});
    const float max_ny = std::max({v[0].y, v[1].y, v[2].y, v[3].y});
    const float min_nz = std::min({v[0].z, v[1].z, v[2].z, v[3].z});
    const float max_nz = std::max({v[0].z, v[1].z, v[2].z, v[3].z});

    if (max_nx < -1.0f || min_nx > 1.0f || max_ny < -1.0f ||
        min_ny > 1.0f || max_nz < -1.0f || min_nz > 1.0f) {
        return {0, 0, 0, 0, 0, 0, false};
    }

    const int ix0 = std::max(0, int(std::floor((min_nx + 1.0f) * 0.5f * float(dx))));
    const int ix1 = std::min(int(dx) - 1, int(std::ceil((max_nx + 1.0f) * 0.5f * float(dx))));
    const int iy0 = std::max(0, int(std::floor((min_ny + 1.0f) * 0.5f * float(dy))));
    const int iy1 = std::min(int(dy) - 1, int(std::ceil((max_ny + 1.0f) * 0.5f * float(dy))));
    const int iz0 = std::max(0, int(std::floor((min_nz + 1.0f) * 0.5f * float(dz))));
    const int iz1 = std::min(int(dz) - 1, int(std::ceil((max_nz + 1.0f) * 0.5f * float(dz))));

    if (ix0 > ix1 || iy0 > iy1 || iz0 > iz1) return {0, 0, 0, 0, 0, 0, false};
    return {uint32_t(ix0), uint32_t(ix1), uint32_t(iy0), uint32_t(iy1), uint32_t(iz0), uint32_t(iz1), true};
}

inline bool same_side(Vec3 v1, Vec3 v2, Vec3 v3, Vec3 v4, Vec3 p) {
    const Vec3 n = cross(sub(v2, v1), sub(v3, v1));
    const float d4 = dot(n, sub(v4, v1)), dp = dot(n, sub(p, v1));
    return (d4 >= 0.0f && dp >= 0.0f) || (d4 <= 0.0f && dp <= 0.0f);
}

inline bool point_in_tetra(const Vec3 v[4], Vec3 p) {
    return same_side(v[0], v[1], v[2], v[3], p) && same_side(v[1], v[2], v[3], v[0], p) &&
           same_side(v[2], v[3], v[0], v[1], p) && same_side(v[3], v[0], v[1], v[2], p);
}

} // namespace detail3d

} // namespace igdc
