#pragma once

#include <algorithm>
#include <cstdint>
#include <tuple>
#include <vector>

namespace igdc {

// Order-independent similarity between two lists of shape primitives (triangles
// or tetrahedra).
//
// 1. Canonical order: each list is sorted by `key` (largest shapes first, then
//    position, orientation and color), so the result never depends on the order
//    in which the encoder happened to emit the shapes. The top_k most significant
//    shapes of each list are kept. The stored lists are not modified, because
//    rendering paints them in emission order (coarse first, fine on top).
// 2. One-to-one matching: every pair (query shape, candidate shape) is scored
//    with `sim` in [0, 1]. Pairs are taken greedily from the most similar down,
//    each shape used at most once; ties go to the earlier shapes in canonical
//    order, so the result is deterministic.
// 3. Score: total similarity of the matched pairs divided by the size of the
//    larger list, so unmatched shapes count as zero. Identical lists score 1.
template <typename Shape, typename KeyFn, typename SimFn>
double match_shapes(const std::vector<Shape>& query, const std::vector<Shape>& cand,
                    size_t top_k, KeyFn key, SimFn sim) {
    auto canonical = [&](const std::vector<Shape>& v) {
        std::vector<Shape> s = v;
        std::stable_sort(s.begin(), s.end(),
                         [&](const Shape& a, const Shape& b) { return key(a) < key(b); });
        if (s.size() > top_k) s.resize(top_k);
        return s;
    };
    const std::vector<Shape> q = canonical(query);
    const std::vector<Shape> c = canonical(cand);
    if (q.empty() || c.empty()) return 0.0;

    struct Pair { double s; uint32_t i, j; };
    std::vector<Pair> pairs;
    pairs.reserve(q.size() * c.size());
    for (uint32_t i = 0; i < q.size(); ++i)
        for (uint32_t j = 0; j < c.size(); ++j) pairs.push_back({sim(q[i], c[j]), i, j});
    std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) {
        if (a.s != b.s) return a.s > b.s;
        if (a.i != b.i) return a.i < b.i;
        return a.j < b.j;
    });

    std::vector<uint8_t> q_used(q.size(), 0), c_used(c.size(), 0);
    double total = 0.0;
    size_t matched = 0;
    const size_t want = std::min(q.size(), c.size());
    for (const Pair& p : pairs) {
        if (q_used[p.i] || c_used[p.j]) continue;
        q_used[p.i] = c_used[p.j] = 1;
        total += p.s;
        if (++matched == want) break;
    }
    return total / static_cast<double>(std::max(q.size(), c.size()));
}

} // namespace igdc
