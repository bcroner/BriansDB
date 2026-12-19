// Search consistency tests: shape order must not change similarity scores, and a
// slightly shifted copy of a scene must still find the original first. Build:
//   g++ -std=c++20 -O2 -Iinclude tests/search_order_test.cpp src/igdc_engine.cpp -o search_order_test
#include "media_db.hpp"
#include <algorithm>
#include <cstdio>
#include <random>
using namespace igdc;

static int fails = 0;
#define CHECK(c, msg) do { if (!(c)) { ++fails; std::printf("FAIL: %s\n", msg); } } while (0)

struct Blob { int x, y, z, r; uint8_t c[4]; };

// Scene of solid-colored boxes on a background, offset by (dx, dy, dz).
static std::vector<uint8_t> scene(const std::vector<Blob>& blobs, int w, int h, int d, int ch,
                                  int dx, int dy, int dz, const uint8_t bg[4]) {
    std::vector<uint8_t> v(size_t(w) * h * d * ch);
    for (int z = 0; z < d; ++z) for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
        const uint8_t* col = bg;
        for (const auto& b : blobs) {
            if (std::abs(x - dx - b.x) <= b.r && std::abs(y - dy - b.y) <= b.r &&
                (d == 1 || std::abs(z - dz - b.z) <= b.r)) col = b.c;
        }
        for (int c = 0; c < ch; ++c) v[((size_t(z) * h + y) * w + x) * ch + c] = col[c];
    }
    return v;
}

static std::vector<Blob> random_blobs(std::mt19937& r, int w, int h, int d, int n, int rmax) {
    std::vector<Blob> b(n);
    for (auto& x : b) {
        x = {int(r() % w), int(r() % h), int(r() % std::max(1, d)), 2 + int(r() % rmax),
             {uint8_t(r()), uint8_t(r()), uint8_t(r()), uint8_t(128 + r() % 128)}};
    }
    return b;
}

int main() {
    std::mt19937 rng(2026);

    // 1. Order invariance.
    {
        const uint8_t bg[4] = {40, 60, 80, 255};
        auto img = scene(random_blobs(rng, 48, 48, 1, 6, 8), 48, 48, 1, 3, 0, 0, 0, bg);
        auto a = encode_lossy_triangles(img, 48, 48, 10.0f);
        auto shuffled = a;
        std::shuffle(shuffled.triangles.begin(), shuffled.triangles.end(), rng);
        const double s_self = compare_triangle_indices(a, a), s_shuf = compare_triangle_indices(a, shuffled);
        std::printf("triangles: %zu, self=%.3f shuffled=%.3f\n", a.triangles.size(), s_self, s_shuf);
        CHECK(s_shuf == s_self, "triangle score independent of shape order");

        std::vector<std::vector<uint8_t>> vol{scene(random_blobs(rng, 16, 16, 16, 5, 4), 16, 16, 16, 4, 0, 0, 0, bg)};
        auto t = encode_lossy_4d_tetras(vol, 16, 16, 16, 8.0f);
        auto tshuf = t;
        std::shuffle(tshuf.tetras.begin(), tshuf.tetras.end(), rng);
        const double t_self = compare_tetra_indices(t, t), t_shuf = compare_tetra_indices(t, tshuf);
        std::printf("tetrahedra: %zu, self=%.3f shuffled=%.3f\n", t.tetras.size(), t_self, t_shuf);
        CHECK(t_shuf == t_self, "tetra score independent of shape order");
    }

    // 2. Shifted 2D query: for each of several scenes, query with a copy shifted by
    //    1-3 pixels and count how often the original scene ranks first.
    int hits2d = 0, trials2d = 0;
    for (int trial = 0; trial < 10; ++trial) {
        MultimodalDB db;
        const uint8_t bg[4] = {uint8_t(rng()), uint8_t(rng()), uint8_t(rng()), 255};
        std::vector<std::vector<Blob>> scenes;
        for (int s = 0; s < 5; ++s) {
            scenes.push_back(random_blobs(rng, 48, 48, 1, 6, 8));
            db.insert("scene" + std::to_string(s), MediaKind::Image2D, {48, 48, 1, 1, 3},
                      scene(scenes.back(), 48, 48, 1, 3, 0, 0, 0, bg), 10.0f);
        }
        for (int s = 0; s < 5; ++s) {
            const int dx = 1 + int(rng() % 3), dy = 1 + int(rng() % 3);
            auto q = encode_lossy_triangles(scene(scenes[s], 48, 48, 1, 3, dx, dy, 0, bg), 48, 48, 10.0f);
            auto hits = db.search_2d(q);
            ++trials2d;
            if (hits.front().label == "scene" + std::to_string(s)) ++hits2d;
        }
    }
    std::printf("shifted 2D queries: original ranked first %d/%d\n", hits2d, trials2d);

    // 3. Shifted 3D query, same idea with 1-2 voxel offsets.
    int hits3d = 0, trials3d = 0;
    for (int trial = 0; trial < 6; ++trial) {
        MultimodalDB db;
        const uint8_t bg[4] = {uint8_t(rng()), uint8_t(rng()), uint8_t(rng()), 255};
        std::vector<std::vector<Blob>> scenes;
        for (int s = 0; s < 4; ++s) {
            scenes.push_back(random_blobs(rng, 16, 16, 16, 5, 4));
            db.insert("vol" + std::to_string(s), MediaKind::Scene3D, {16, 16, 16, 1, 4},
                      scene(scenes.back(), 16, 16, 16, 4, 0, 0, 0, bg), 8.0f);
        }
        for (int s = 0; s < 4; ++s) {
            const int dx = 1 + int(rng() % 2), dy = 1 + int(rng() % 2), dz = 1 + int(rng() % 2);
            std::vector<std::vector<uint8_t>> qv{scene(scenes[s], 16, 16, 16, 4, dx, dy, dz, bg)};
            auto hits = db.search_3d4d(encode_lossy_4d_tetras(qv, 16, 16, 16, 8.0f));
            ++trials3d;
            if (hits.front().label == "vol" + std::to_string(s)) ++hits3d;
        }
    }
    std::printf("shifted 3D queries: original ranked first %d/%d\n", hits3d, trials3d);
    CHECK(hits2d * 10 >= trials2d * 8, "shifted 2D queries find the original at least 80% of the time");
    CHECK(hits3d * 10 >= trials3d * 8, "shifted 3D queries find the original at least 80% of the time");

    std::printf("failures: %d\n", fails);
    return fails ? 1 : 0;
}
