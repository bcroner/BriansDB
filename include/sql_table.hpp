#pragma once
// A table: rows, ordered and spatial indexes, and its IGDC-compressed columnar
// form. Rows are stored on disk in chunks of 65,536; each chunk keeps its
// compressed bytes until a row in it changes, so saving a large table after a
// small change compresses only the chunks that changed.

#include "igdc.hpp"
#include "sql_value.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

namespace briansdb::sql {

struct ColumnDef {
    std::string name;
    ColType     type = ColType::Text;
    bool        not_null = false;
    bool        autoincrement = false;
    CellValue   default_value{};
};

// ---------------- byte streams ----------------

namespace storage {

class Writer {
public:
    std::vector<uint8_t> bytes;
    void u8(uint8_t v) { bytes.push_back(v); }
    void u32(uint32_t v) { for (int b = 0; b < 4; ++b) bytes.push_back(static_cast<uint8_t>(v >> (8 * b))); }
    void u64(uint64_t v) { for (int b = 0; b < 8; ++b) bytes.push_back(static_cast<uint8_t>(v >> (8 * b))); }
    void str(std::string_view s) { u32(static_cast<uint32_t>(s.size())); bytes.insert(bytes.end(), s.begin(), s.end()); }
    void blob(std::span<const uint8_t> b) { u64(b.size()); bytes.insert(bytes.end(), b.begin(), b.end()); }
};

class Reader {
public:
    explicit Reader(std::span<const uint8_t> in) : in_(in) {}
    std::span<const uint8_t> take(uint64_t n) {
        if (n > in_.size() - at_) throw std::runtime_error("Damaged SQL table data: truncated");
        const auto s = in_.subspan(at_, static_cast<size_t>(n));
        at_ += static_cast<size_t>(n);
        return s;
    }
    uint8_t u8() { return take(1)[0]; }
    uint32_t u32() { uint32_t v = 0; const auto s = take(4); for (size_t b = 0; b < 4; ++b) v |= uint32_t(s[b]) << (8 * b); return v; }
    uint64_t u64() { uint64_t v = 0; const auto s = take(8); for (size_t b = 0; b < 8; ++b) v |= uint64_t(s[b]) << (8 * b); return v; }
    std::string str() { const auto s = take(u32()); return std::string(s.begin(), s.end()); }
    std::span<const uint8_t> blob() { return take(u64()); }
    bool done() const { return at_ == in_.size(); }

private:
    std::span<const uint8_t> in_;
    size_t at_ = 0;
};

// One stream of bytes: a method byte, then the size and the data. Method 0 is
// stored, 1 is an IGDC archive (generic mode, or context-model text if that is clearly smaller).
inline void put_packed(Writer& w, const std::vector<uint8_t>& raw) {
    if (raw.size() >= 48) {
        std::vector<uint8_t> best = igdc::compress(raw, igdc::StreamType::GenericBinary);
        std::vector<uint8_t> cm = igdc::compress(raw, igdc::StreamType::TextCM);
        // The context model reads back several times slower, so it has to earn its place.
        if (cm.size() < best.size() - best.size() / 16) best = std::move(cm);
        if (best.size() < raw.size()) {
            w.u8(1);
            w.u64(raw.size());
            w.blob(best);
            return;
        }
    }
    w.u8(0);
    w.blob(raw);
}

inline std::vector<uint8_t> get_packed(Reader& r, uint64_t expected) {
    const uint8_t method = r.u8();
    std::vector<uint8_t> raw;
    if (method == 0) {
        const auto s = r.blob();
        raw.assign(s.begin(), s.end());
    } else if (method == 1) {
        if (r.u64() != expected) throw std::runtime_error("Damaged SQL table data: size");
        raw = igdc::decompress(r.blob());
    } else {
        throw std::runtime_error("Damaged SQL table data: method");
    }
    if (raw.size() != expected) throw std::runtime_error("Damaged SQL table data: size");
    return raw;
}

// Integers: kept as they are or as differences from the previous one, zigzag
// mapped, then split into byte planes (all lowest bytes first) as wide as the
// largest value needs.
inline void put_ints(Writer& w, const std::vector<int64_t>& v) {
    const auto zigzag = [](uint64_t x) { return (x << 1) ^ (0 - (x >> 63)); };
    std::vector<uint64_t> best;
    uint8_t best_mode = 0;
    uint64_t best_bits = ~uint64_t(0);
    for (uint8_t mode = 0; mode < 2; ++mode) {
        std::vector<uint64_t> z(v.size());
        uint64_t prev = 0, bits = 0;
        for (size_t i = 0; i < v.size(); ++i) {
            const auto x = static_cast<uint64_t>(v[i]);
            z[i] = zigzag(mode ? x - prev : x);
            prev = x;
            bits += static_cast<uint64_t>(std::bit_width(z[i]));
        }
        if (bits < best_bits) { best_bits = bits; best = std::move(z); best_mode = mode; }
    }
    uint64_t all = 0;
    for (uint64_t x : best) all |= x;
    const auto width = static_cast<uint8_t>((std::bit_width(all) + 7) / 8);
    w.u8(best_mode);
    w.u8(width);
    std::vector<uint8_t> planes;
    planes.reserve(best.size() * width);
    for (uint8_t b = 0; b < width; ++b)
        for (uint64_t x : best) planes.push_back(static_cast<uint8_t>(x >> (8 * b)));
    put_packed(w, planes);
}

inline std::vector<int64_t> get_ints(Reader& r, size_t n) {
    const uint8_t mode = r.u8(), width = r.u8();
    if (mode > 1 || width > 8) throw std::runtime_error("Damaged SQL table data: integers");
    const std::vector<uint8_t> planes = get_packed(r, uint64_t(n) * width);
    std::vector<int64_t> v(n);
    uint64_t prev = 0;
    for (size_t i = 0; i < n; ++i) {
        uint64_t z = 0;
        for (size_t b = 0; b < width; ++b) z |= uint64_t(planes[b * n + i]) << (8 * b);
        uint64_t x = (z >> 1) ^ (0 - (z & 1));
        if (mode) x += prev;
        prev = x;
        v[i] = static_cast<int64_t>(x);
    }
    return v;
}

inline void put_doubles(Writer& w, const std::vector<double>& v) {
    std::vector<uint8_t> planes;
    planes.reserve(v.size() * 8);
    for (int b = 7; b >= 0; --b)
        for (double d : v) planes.push_back(static_cast<uint8_t>(std::bit_cast<uint64_t>(d) >> (8 * b)));
    put_packed(w, planes);
}

inline std::vector<double> get_doubles(Reader& r, size_t n) {
    const std::vector<uint8_t> planes = get_packed(r, uint64_t(n) * 8);
    std::vector<double> v(n);
    for (size_t i = 0; i < n; ++i) {
        uint64_t x = 0;
        for (size_t b = 0; b < 8; ++b) x = x << 8 | planes[b * n + i];
        v[i] = std::bit_cast<double>(x);
    }
    return v;
}

// Calls work(0) .. work(n - 1) on as many threads as the machine has. An error
// in any of them is thrown again here after all have stopped.
template <typename Work>
inline void in_parallel(size_t n, Work work) {
    const size_t threads = std::min<size_t>(n, std::max(1U, std::thread::hardware_concurrency()));
    if (threads <= 1) {
        for (size_t i = 0; i < n; ++i) work(i);
        return;
    }
    std::atomic<size_t> next{0};
    std::mutex guard;
    std::exception_ptr error;
    const auto loop = [&] {
        for (size_t i; (i = next.fetch_add(1)) < n;) {
            try {
                work(i);
            } catch (...) {
                const std::lock_guard<std::mutex> hold(guard);
                if (!error) error = std::current_exception();
                next = n;
            }
        }
    };
    {
        std::vector<std::thread> pool;
        struct JoinAll { std::vector<std::thread>& p; ~JoinAll() { for (auto& t : p) t.join(); } } join{pool};
        pool.reserve(threads - 1);
        for (size_t t = 1; t < threads; ++t) {
            try { pool.emplace_back(loop); } catch (const std::system_error&) { break; }   // no more threads: fewer will do
        }
        loop();
    }
    if (error) std::rethrow_exception(error);
}

} // namespace storage

// ---------------- spatial index ----------------

// A packed R-tree over the first covered() rows: boxes are sorted into tiles
// (x, then y, then z) and grouped 16 to a node, level by level. Rows added
// later are checked one by one until the tree is rebuilt.
class BoxTree {
public:
    void clear() { nodes_.clear(); items_.clear(); covered_ = 0; }
    size_t covered() const { return covered_; }

    void build(const std::vector<Row>& rows, size_t col) {
        clear();
        std::vector<Entry> e;
        for (size_t i = 0; i < rows.size(); ++i)
            if (const auto* b = std::get_if<BBox3D>(&rows[i][col])) e.push_back({*b, i});
        covered_ = rows.size();
        if (e.empty()) return;
        const auto center = [](const BBox3D& b, int axis) {
            return axis == 0 ? b.min_x + b.max_x : axis == 1 ? b.min_y + b.max_y : b.min_z + b.max_z;
        };
        const auto by = [&](int axis) {
            return [axis, center](const Entry& a, const Entry& b) {
                const double p = center(a.box, axis), q = center(b.box, axis);
                return p != q ? p < q : a.row < b.row;
            };
        };
        const auto slices = static_cast<size_t>(std::ceil(std::cbrt(double(e.size()) / kFan)));
        const size_t slab = (e.size() + slices - 1) / slices;
        std::sort(e.begin(), e.end(), by(0));
        for (size_t a = 0; a < e.size(); a += slab) {
            const auto xb = e.begin() + std::ptrdiff_t(a), xe = e.begin() + std::ptrdiff_t(std::min(e.size(), a + slab));
            std::sort(xb, xe, by(1));
            const auto n = static_cast<size_t>(xe - xb), run = (n + slices - 1) / slices;
            for (size_t c = 0; c < n; c += run) std::sort(xb + std::ptrdiff_t(c), xb + std::ptrdiff_t(std::min(n, c + run)), by(2));
        }
        items_ = std::move(e);
        // leaves, then parents, ending with one root
        size_t begin = 0;
        for (size_t i = 0; i < items_.size(); i += kFan) {
            Node n{items_[i].box, i, std::min(items_.size(), i + kFan), true};
            for (size_t j = i; j < n.end; ++j) grow(n.box, items_[j].box);
            nodes_.push_back(n);
        }
        while (nodes_.size() - begin > 1) {
            const size_t end = nodes_.size();
            for (size_t i = begin; i < end; i += kFan) {
                Node n{nodes_[i].box, i, std::min(end, i + kFan), false};
                for (size_t j = i; j < n.end; ++j) grow(n.box, nodes_[j].box);
                nodes_.push_back(n);
            }
            begin = end;
        }
    }

    // Rows (among the covered ones) whose box intersects q, in no particular order.
    void query(const BBox3D& q, std::vector<size_t>& out) const {
        if (nodes_.empty()) return;
        std::vector<size_t> stack{nodes_.size() - 1};
        while (!stack.empty()) {
            const Node& n = nodes_[stack.back()];
            stack.pop_back();
            if (!n.box.intersects(q)) continue;
            for (size_t i = n.begin; i < n.end; ++i) {
                if (!n.leaf) stack.push_back(i);
                else if (items_[i].box.intersects(q)) out.push_back(items_[i].row);
            }
        }
    }

private:
    static constexpr size_t kFan = 16;
    struct Entry { BBox3D box; size_t row; };
    struct Node { BBox3D box; size_t begin, end; bool leaf; };
    static void grow(BBox3D& a, const BBox3D& b) {
        a.min_x = std::min(a.min_x, b.min_x); a.min_y = std::min(a.min_y, b.min_y); a.min_z = std::min(a.min_z, b.min_z);
        a.max_x = std::max(a.max_x, b.max_x); a.max_y = std::max(a.max_y, b.max_y); a.max_z = std::max(a.max_z, b.max_z);
    }
    std::vector<Entry> items_;
    std::vector<Node> nodes_;
    size_t covered_ = 0;
};

// ---------------- table ----------------

struct Index {
    std::string name;                // empty for the ones made by PRIMARY KEY and UNIQUE
    std::vector<int> cols;
    bool unique = false, primary = false, spatial = false;
    std::multimap<Row, size_t, RowLess> entries;     // key -> row number
    mutable BoxTree tree;                            // spatial only; built on demand
    mutable bool tree_stale = false;

    Row key(const Row& r) const {
        Row k;
        k.reserve(cols.size());
        for (int c : cols) k.push_back(r[static_cast<size_t>(c)]);
        return k;
    }
    static bool has_null(const Row& k) { return std::any_of(k.begin(), k.end(), is_null); }
};

struct Table {
    static constexpr size_t kChunkRows = 65536;

    std::string            name;
    std::vector<ColumnDef> columns;
    std::vector<Row>       rows;
    std::vector<Index>     indexes;
    int64_t                next_auto = 1;

    [[nodiscard]] int column_index(std::string_view col_name) const {
        for (size_t i = 0; i < columns.size(); ++i)
            if (same_name(columns[i].name, col_name)) return static_cast<int>(i);
        return -1;
    }

    // ---- changes; every one is complete or has no effect ----

    void append(std::vector<Row> added) {
        check_unique({}, added);
        invalidate_from(rows.size());
        rows.reserve(std::max(rows.size() + added.size(), rows.capacity()));
        for (Row& r : added) {
            for (Index& ix : indexes)
                if (!ix.spatial) ix.entries.emplace(ix.key(r), rows.size());
            rows.push_back(std::move(r));
        }
    }

    // Replaces rows[at[i]] with changed[i]; `at` is ascending.
    void replace(const std::vector<size_t>& at, std::vector<Row> changed) {
        check_unique(at, changed);
        for (size_t i = 0; i < at.size(); ++i) {
            Row& old = rows[at[i]];
            for (Index& ix : indexes) {
                Row before = ix.key(old), after = ix.key(changed[i]);
                if (compare_rows(before, after) == 0) continue;
                if (ix.spatial) { ix.tree_stale = true; continue; }
                erase_entry(ix, before, at[i]);
                ix.entries.emplace(std::move(after), at[i]);
            }
            old = std::move(changed[i]);
            invalidate_chunk(at[i] / kChunkRows);
        }
    }

    // Removes the rows listed in `at` (ascending).
    void erase(const std::vector<size_t>& at) {
        if (at.empty()) return;
        constexpr size_t kGone = std::numeric_limits<size_t>::max();
        invalidate_from(at.front());
        std::vector<size_t> moved(rows.size());
        size_t kept = 0, next = 0;
        for (size_t i = 0; i < rows.size(); ++i) {
            if (next < at.size() && at[next] == i) { moved[i] = kGone; ++next; continue; }
            moved[i] = kept;
            if (kept != i) rows[kept] = std::move(rows[i]);
            ++kept;
        }
        rows.resize(kept);
        for (Index& ix : indexes) {
            ix.tree_stale = true;
            for (auto it = ix.entries.begin(); it != ix.entries.end();) {
                if (moved[it->second] == kGone) it = ix.entries.erase(it);
                else { it->second = moved[it->second]; ++it; }
            }
        }
    }

    void add_index(Index ix) {
        ix.spatial = ix.cols.size() == 1 && columns[size_t(ix.cols[0])].type == ColType::BBox3D;
        fill_index(ix);
        indexes.push_back(std::move(ix));
    }

    const BoxTree& box_tree(const Index& ix) const {
        const size_t loose = rows.size() - std::min(rows.size(), ix.tree.covered());
        if (ix.tree_stale || loose > 256 + ix.tree.covered() / 4) {
            ix.tree.build(rows, size_t(ix.cols[0]));
            ix.tree_stale = false;
        }
        return ix.tree;
    }

    void add_column(ColumnDef c) {
        for (Row& r : rows) r.push_back(c.default_value);
        columns.push_back(std::move(c));
        chunks_.clear();
    }

    void drop_column(size_t col) {
        for (const Index& ix : indexes)
            if (std::count(ix.cols.begin(), ix.cols.end(), int(col)))
                throw std::runtime_error("Column " + columns[col].name + " is part of an index or key; drop that first");
        for (Row& r : rows) r.erase(r.begin() + std::ptrdiff_t(col));
        columns.erase(columns.begin() + std::ptrdiff_t(col));
        for (Index& ix : indexes)
            for (int& c : ix.cols) if (c > int(col)) --c;
        chunks_.clear();
    }

    // ---- storage ----

    // The whole table as one byte string: definition, then compressed chunks.
    [[nodiscard]] std::vector<uint8_t> compress_columnar_igdc() const {
        storage::Writer w;
        w.str(name);
        w.u32(static_cast<uint32_t>(columns.size()));
        for (const ColumnDef& c : columns) {
            w.str(c.name);
            w.u8(static_cast<uint8_t>(c.type));
            w.u8(static_cast<uint8_t>((c.not_null ? 1 : 0) | (c.autoincrement ? 2 : 0) | (is_null(c.default_value) ? 0 : 4)));
            if (!is_null(c.default_value)) encode_column(w, c.type, 1, [&](size_t) -> const CellValue& { return c.default_value; });
        }
        w.u32(static_cast<uint32_t>(indexes.size()));
        for (const Index& ix : indexes) {
            w.str(ix.name);
            w.u8(static_cast<uint8_t>((ix.unique ? 1 : 0) | (ix.primary ? 2 : 0)));
            w.u32(static_cast<uint32_t>(ix.cols.size()));
            for (int c : ix.cols) w.u32(static_cast<uint32_t>(c));
        }
        w.u64(static_cast<uint64_t>(next_auto));
        w.u64(rows.size());
        const size_t n_chunks = (rows.size() + kChunkRows - 1) / kChunkRows;
        chunks_.resize(n_chunks);
        std::vector<size_t> missing;
        for (size_t k = 0; k < n_chunks; ++k) if (!chunks_[k]) missing.push_back(k);
        const size_t nc = columns.size();
        std::vector<storage::Writer> parts(missing.size() * nc);
        storage::in_parallel(parts.size(), [&](size_t p) {
            const size_t b = missing[p / nc] * kChunkRows, c = p % nc;
            encode_column(parts[p], columns[c].type, std::min(kChunkRows, rows.size() - b),
                          [&](size_t i) -> const CellValue& { return rows[b + i][c]; });
        });
        for (size_t m = 0; m < missing.size(); ++m) {
            std::vector<uint8_t> all;
            for (size_t c = 0; c < nc; ++c) {
                storage::Writer cw;                  // each column's size first, so that columns can be read side by side
                cw.blob(parts[m * nc + c].bytes);
                all.insert(all.end(), cw.bytes.begin(), cw.bytes.end());
            }
            chunks_[missing[m]] = std::make_shared<const std::vector<uint8_t>>(std::move(all));
        }
        for (size_t k = 0; k < n_chunks; ++k) w.blob(*chunks_[k]);
        return std::move(w.bytes);
    }

    static Table from_columnar_igdc(std::span<const uint8_t> bytes) {
        storage::Reader r(bytes);
        Table t;
        t.name = r.str();
        const uint32_t ncol = r.u32();
        for (uint32_t c = 0; c < ncol; ++c) {
            ColumnDef d;
            d.name = r.str();
            const uint8_t type = r.u8(), flags = r.u8();
            if (type < 1 || type > 4 || flags > 7) throw std::runtime_error("Damaged SQL table data: column");
            d.type = ColType(type);
            d.not_null = flags & 1;
            d.autoincrement = flags & 2;
            if (flags & 4) d.default_value = decode_column(r, d.type, 1).at(0);
            t.columns.push_back(std::move(d));
        }
        const uint32_t nidx = r.u32();
        std::vector<Index> made;
        for (uint32_t i = 0; i < nidx; ++i) {
            Index ix;
            ix.name = r.str();
            const uint8_t flags = r.u8();
            ix.unique = flags & 1;
            ix.primary = flags & 2;
            const uint32_t n = r.u32();
            for (uint32_t c = 0; c < n; ++c) {
                const uint32_t col = r.u32();
                if (col >= ncol) throw std::runtime_error("Damaged SQL table data: index");
                ix.cols.push_back(int(col));
            }
            if (ix.cols.empty()) throw std::runtime_error("Damaged SQL table data: index");
            made.push_back(std::move(ix));
        }
        t.next_auto = static_cast<int64_t>(r.u64());
        const uint64_t nrows = r.u64();
        if (ncol == 0 && nrows) throw std::runtime_error("Damaged SQL table data: rows without columns");
        std::vector<std::span<const uint8_t>> parts;
        for (uint64_t b = 0; b < nrows; b += kChunkRows) {
            const auto chunk = r.blob();
            storage::Reader cr(chunk);
            for (uint32_t c = 0; c < ncol; ++c) parts.push_back(cr.blob());
            if (!cr.done()) throw std::runtime_error("Damaged SQL table data: chunk");
            t.chunks_.push_back(std::make_shared<const std::vector<uint8_t>>(chunk.begin(), chunk.end()));
        }
        t.rows.resize(static_cast<size_t>(nrows), Row(ncol));
        storage::in_parallel(parts.size(), [&](size_t p) {
            const size_t b = p / ncol * kChunkRows, c = p % ncol, n = std::min(kChunkRows, t.rows.size() - b);
            storage::Reader cr(parts[p]);
            std::vector<CellValue> cells = decode_column(cr, t.columns[c].type, n);
            if (!cr.done()) throw std::runtime_error("Damaged SQL table data: column");
            for (size_t i = 0; i < n; ++i) t.rows[b + i][c] = std::move(cells[i]);
        });
        if (!r.done()) throw std::runtime_error("Damaged SQL table data: trailing bytes");
        for (Index& ix : made) t.add_index(std::move(ix));
        return t;
    }

private:
    mutable std::vector<std::shared_ptr<const std::vector<uint8_t>>> chunks_;

    void invalidate_chunk(size_t k) { if (k < chunks_.size()) chunks_[k].reset(); }
    void invalidate_from(size_t row) { if (chunks_.size() > row / kChunkRows) chunks_.resize(row / kChunkRows); }

    static int compare_rows(const Row& a, const Row& b) {
        for (size_t i = 0; i < a.size(); ++i)
            if (const int c = compare_values(a[i], b[i])) return c;
        // 2 and 2.0 compare equal, but a column holds one type, so equal keys are identical
        return 0;
    }

    static void erase_entry(Index& ix, const Row& key, size_t row) {
        const auto [b, e] = ix.entries.equal_range(key);
        for (auto it = b; it != e; ++it)
            if (it->second == row) { ix.entries.erase(it); return; }
    }

    [[noreturn]] void duplicate(const Index& ix, const Row& key) const {
        std::string cols, vals;
        for (size_t i = 0; i < ix.cols.size(); ++i) {
            cols += (i ? ", " : "") + columns[size_t(ix.cols[i])].name;
            vals += (i ? ", " : "") + value_text(key[i]);
        }
        throw std::runtime_error(std::string(ix.primary ? "Duplicate primary key" : "Duplicate value for unique column") +
                                 " in " + name + ": " + cols + " = " + vals);
    }

    // `leaving` (ascending) are rows whose present keys are being replaced.
    void check_unique(const std::vector<size_t>& leaving, const std::vector<Row>& arriving) const {
        for (const Index& ix : indexes) {
            if (!ix.unique) continue;
            std::vector<Row> keys;
            keys.reserve(arriving.size());
            for (const Row& r : arriving) {
                Row k = ix.key(r);
                if (Index::has_null(k)) continue;   // NULLs are never equal to each other
                const auto [b, e] = ix.entries.equal_range(k);
                for (auto it = b; it != e; ++it)
                    if (!std::binary_search(leaving.begin(), leaving.end(), it->second)) duplicate(ix, k);
                keys.push_back(std::move(k));
            }
            if (keys.size() < 2) continue;
            std::sort(keys.begin(), keys.end(), RowLess{});
            for (size_t i = 1; i < keys.size(); ++i)
                if (compare_rows(keys[i - 1], keys[i]) == 0) duplicate(ix, keys[i]);
        }
    }

    void fill_index(Index& ix) const {
        if (ix.spatial) { ix.tree_stale = true; return; }
        std::vector<std::pair<Row, size_t>> all;
        all.reserve(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) all.emplace_back(ix.key(rows[i]), i);
        std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) {
            const int c = compare_rows(a.first, b.first);
            return c != 0 ? c < 0 : a.second < b.second;
        });
        if (ix.unique)
            for (size_t i = 1; i < all.size(); ++i)
                if (!Index::has_null(all[i].first) && compare_rows(all[i - 1].first, all[i].first) == 0) duplicate(ix, all[i].first);
        for (auto& p : all) ix.entries.emplace_hint(ix.entries.end(), std::move(p.first), p.second);
    }

    template <typename CellAt>
    static void encode_column(storage::Writer& w, ColType type, size_t n, CellAt cell) {
        std::vector<uint8_t> nulls((n + 7) / 8, 0);
        bool any = false;
        for (size_t i = 0; i < n; ++i)
            if (is_null(cell(i))) { nulls[i >> 3] |= static_cast<uint8_t>(1U << (i & 7)); any = true; }
        w.u8(any ? 1 : 0);
        if (any) storage::put_packed(w, nulls);
        switch (type) {
            case ColType::Int64: {
                std::vector<int64_t> v;
                for (size_t i = 0; i < n; ++i) if (!is_null(cell(i))) v.push_back(std::get<int64_t>(cell(i)));
                storage::put_ints(w, v);
                break;
            }
            case ColType::Double: {
                std::vector<double> v;
                for (size_t i = 0; i < n; ++i) if (!is_null(cell(i))) v.push_back(std::get<double>(cell(i)));
                storage::put_doubles(w, v);
                break;
            }
            case ColType::BBox3D: {
                std::vector<double> v;
                for (double BBox3D::*m : kBoxFields)
                    for (size_t i = 0; i < n; ++i) if (!is_null(cell(i))) v.push_back(std::get<BBox3D>(cell(i)).*m);
                storage::put_doubles(w, v);
                break;
            }
            case ColType::Text: {
                std::vector<int64_t> len;
                std::vector<uint8_t> all;
                for (size_t i = 0; i < n; ++i) {
                    if (is_null(cell(i))) continue;
                    const auto& s = std::get<std::string>(cell(i));
                    len.push_back(static_cast<int64_t>(s.size()));
                    all.insert(all.end(), s.begin(), s.end());
                }
                storage::put_ints(w, len);
                w.u64(all.size());
                storage::put_packed(w, all);
                break;
            }
        }
    }

    static std::vector<CellValue> decode_column(storage::Reader& r, ColType type, size_t n) {
        std::vector<CellValue> out(n);
        std::vector<size_t> at;
        const uint8_t any = r.u8();
        if (any > 1) throw std::runtime_error("Damaged SQL table data: null flag");
        std::vector<uint8_t> nulls;
        if (any) nulls = storage::get_packed(r, (n + 7) / 8);
        for (size_t i = 0; i < n; ++i)
            if (!any || !((nulls[i >> 3] >> (i & 7)) & 1U)) at.push_back(i);
        switch (type) {
            case ColType::Int64: {
                const auto v = storage::get_ints(r, at.size());
                for (size_t i = 0; i < at.size(); ++i) out[at[i]] = v[i];
                break;
            }
            case ColType::Double: {
                const auto v = storage::get_doubles(r, at.size());
                for (size_t i = 0; i < at.size(); ++i) out[at[i]] = v[i];
                break;
            }
            case ColType::BBox3D: {
                const auto v = storage::get_doubles(r, at.size() * 6);
                for (size_t i = 0; i < at.size(); ++i) {
                    BBox3D b;
                    for (size_t m = 0; m < 6; ++m) b.*kBoxFields[m] = v[m * at.size() + i];
                    out[at[i]] = b;
                }
                break;
            }
            case ColType::Text: {
                const auto len = storage::get_ints(r, at.size());
                const uint64_t total = r.u64();
                const std::vector<uint8_t> all = storage::get_packed(r, total);
                uint64_t p = 0;
                for (size_t i = 0; i < at.size(); ++i) {
                    if (len[i] < 0 || uint64_t(len[i]) > total - p) throw std::runtime_error("Damaged SQL table data: text length");
                    out[at[i]] = std::string(reinterpret_cast<const char*>(all.data()) + p, size_t(len[i]));
                    p += uint64_t(len[i]);
                }
                if (p != total) throw std::runtime_error("Damaged SQL table data: text length");
                break;
            }
        }
        return out;
    }

    static constexpr std::array<double BBox3D::*, 6> kBoxFields = {
        &BBox3D::min_x, &BBox3D::min_y, &BBox3D::min_z, &BBox3D::max_x, &BBox3D::max_y, &BBox3D::max_z};
};

} // namespace briansdb::sql
