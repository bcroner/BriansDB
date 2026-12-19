// Media database tests: .bdb save/reload fidelity, clip extraction, self-match search.
#include "media_db.hpp"
#include <cstdio>
#include <random>
using namespace igdc;
static int fails = 0;
#define CHECK(c, msg) do { if (!(c)) { ++fails; std::printf("FAIL: %s\n", msg); } } while (0)

static std::vector<uint8_t> blobs(std::mt19937& r, size_t n, int smooth) {
    std::vector<uint8_t> v(n); int acc = r() % 256;
    for (auto& x : v) { acc += int(r() % (2 * smooth + 1)) - smooth; x = uint8_t(acc); }
    return v;
}

int main() {
    std::mt19937 r(5);
    MultimodalDB db;
    const auto img = blobs(r, 32 * 32 * 3, 4), img2 = blobs(r, 32 * 32 * 3, 40);
    const auto vid = blobs(r, 16 * 16 * 6 * 3, 3);
    const auto v3 = blobs(r, 8 * 8 * 8 * 4, 5), v4 = blobs(r, 8 * 8 * 8 * 2 * 4, 5);
    db.insert("img_a", MediaKind::Image2D, {32, 32, 1, 1, 3}, img);
    db.insert("img_b", MediaKind::Image2D, {32, 32, 1, 1, 3}, img2);
    db.insert("vid", MediaKind::Video2D, {16, 16, 1, 6, 3}, vid);
    db.insert("vol3d", MediaKind::Scene3D, {8, 8, 8, 1, 4}, v3);
    db.insert("vol4d", MediaKind::Scene4D, {8, 8, 8, 2, 4}, v4);
    db.save_db("/tmp/t.bdb");
    MultimodalDB re; re.load_db("/tmp/t.bdb");
    CHECK(re.size() == 5, "record count");

    // Full-extent clips must equal the original raw data after decompression.
    struct { uint64_t id; const std::vector<uint8_t>* raw; Dimensions4D d; const char* n; } cases[] = {
        {1, &img, {32, 32, 1, 1, 3}, "image"}, {3, &vid, {16, 16, 1, 6, 3}, "video"},
        {4, &v3, {8, 8, 8, 1, 4}, "3d"}, {5, &v4, {8, 8, 8, 2, 4}, "4d"}};
    for (auto& c : cases) {
        auto clip = decompress(re.extract_clip_igdc(c.id, {0, c.d.width, 0, c.d.height, 0, c.d.depth, 0, c.d.frames}));
        CHECK(clip == *c.raw, c.n);
        std::printf("full clip %-5s lossless=%d\n", c.n, int(clip == *c.raw));
    }
    for (size_t i = 0; i < re.size(); ++i) {
        const auto& a = db.get_record(i); const auto& b = re.get_record(i);
        CHECK(a.index_2d.triangles.size() == b.index_2d.triangles.size(), "triangle index survives reload");
        CHECK(a.index_3d4d.tetras.size() == b.index_3d4d.tetras.size(), "tetra index survives reload");
        std::printf("record %zu: %zu triangles, %zu tetrahedra\n", i, b.index_2d.triangles.size(), b.index_3d4d.tetras.size());
    }
    // Video stored with IGDC video: more than 180 frames, other channel counts, partial clips.
    {
        MultimodalDB vdb;
        const auto longv = blobs(r, 6 * 5 * 200 * 3, 2), gray = blobs(r, 9 * 7 * 5 * 1, 3), rgba = blobs(r, 8 * 6 * 4 * 4, 3);
        const uint64_t a = vdb.insert("long", MediaKind::Video2D, {6, 5, 1, 200, 3}, longv);
        const uint64_t g = vdb.insert("gray", MediaKind::Video2D, {9, 7, 1, 5, 1}, gray);
        const uint64_t q = vdb.insert("rgba", MediaKind::Video2D, {8, 6, 1, 4, 4}, rgba);
        vdb.save_db("/tmp/tv.bdb");
        MultimodalDB rv; rv.load_db("/tmp/tv.bdb");
        CHECK(decompress(rv.extract_clip_igdc(a, {0, 6, 0, 5, 0, 1, 0, 200})) == longv, "200-frame video, all frames");
        CHECK(decompress(rv.extract_clip_igdc(g, {0, 9, 0, 7, 0, 1, 0, 5})) == gray, "grayscale video");
        CHECK(decompress(rv.extract_clip_igdc(q, {0, 8, 0, 6, 0, 1, 0, 4})) == rgba, "RGBA video");
        // partial clip: frames 190..199, x 1..4, y 2..4
        std::vector<uint8_t> want;
        for (uint32_t f = 190; f < 200; ++f)
            for (uint32_t y = 2; y < 5; ++y)
                for (uint32_t x = 1; x < 5; ++x)
                    for (uint32_t c = 0; c < 3; ++c) want.push_back(longv[((size_t(f) * 5 + y) * 6 + x) * 3 + c]);
        CHECK(decompress(rv.extract_clip_igdc(a, {1, 5, 2, 5, 0, 1, 190, 200})) == want, "partial clip past frame 180");
        std::printf("IGDC video records: long/gray/rgba/partial checked\n");
    }

    auto show = [](const char* q, const std::vector<SearchHit>& h) {
        std::printf("%s:", q); for (auto& x : h) std::printf("  %s(%.3f@%u)", x.label.c_str(), x.score, x.matched_frame_offset); std::printf("\n"); };
    auto h1 = re.search_2d(re.get_record(0).index_2d); show("query img_a", h1);
    CHECK(h1.front().label == "img_a", "image self-match ranks first");
    auto h2 = re.search_3d4d(re.get_record(4).index_3d4d); show("query vol4d", h2);
    CHECK(h2.front().label == "vol4d", "4D self-match ranks first");
    auto h3 = re.search_3d4d(re.get_record(3).index_3d4d); show("query vol3d", h3);
    CHECK(h3.front().label == "vol3d", "3D self-match ranks first");
    std::printf("failures: %d\n", fails);
    return fails ? 1 : 0;
}
