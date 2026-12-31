#pragma once
// Values of the SQL engine: the cell type, comparison and text form.

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace briansdb::sql {

enum class ColType : uint8_t {
    Int64  = 1,
    Double = 2,
    Text   = 3,
    BBox3D = 4
};

struct BBox3D {
    double min_x = 0.0, min_y = 0.0, min_z = 0.0;
    double max_x = 0.0, max_y = 0.0, max_z = 0.0;

    [[nodiscard]] bool intersects(const BBox3D& q) const noexcept {
        return !(max_x < q.min_x || min_x > q.max_x ||
                 max_y < q.min_y || min_y > q.max_y ||
                 max_z < q.min_z || min_z > q.max_z);
    }
    [[nodiscard]] bool contains(const BBox3D& q) const noexcept {
        return min_x <= q.min_x && max_x >= q.max_x && min_y <= q.min_y && max_y >= q.max_y &&
               min_z <= q.min_z && max_z >= q.max_z;
    }
    [[nodiscard]] double volume() const noexcept {
        return (max_x - min_x) * (max_y - min_y) * (max_z - min_z);
    }
};

using Null = std::monostate;
using CellValue = std::variant<Null, int64_t, double, std::string, BBox3D>;
using Row = std::vector<CellValue>;

inline bool is_null(const CellValue& v) { return std::holds_alternative<Null>(v); }

inline std::string to_upper(std::string_view s) {
    std::string out(s);
    for (char& ch : out) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    return out;
}
inline std::string to_lower(std::string_view s) {
    std::string out(s);
    for (char& ch : out) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return out;
}
inline bool same_name(std::string_view a, std::string_view b) { return to_lower(a) == to_lower(b); }

inline const char* type_name(ColType t) {
    switch (t) {
        case ColType::Int64:  return "INT64";
        case ColType::Double: return "DOUBLE";
        case ColType::Text:   return "TEXT";
        case ColType::BBox3D: return "BBOX3D";
    }
    return "?";
}

// 0 null, 1 number, 2 text, 3 box: values of different classes do not compare.
inline int value_class(const CellValue& v) {
    switch (v.index()) {
        case 0: return 0;
        case 1: case 2: return 1;
        case 3: return 2;
        default: return 3;
    }
}

// Exact comparison of an integer with a double (no rounding of large integers).
inline int compare_int_double(int64_t i, double d) {
    if (d >= 9223372036854775808.0) return -1;
    if (d < -9223372036854775808.0) return 1;
    const double whole = std::trunc(d);
    const auto t = static_cast<int64_t>(whole);
    if (i != t) return i < t ? -1 : 1;
    const double frac = d - whole;
    return frac > 0 ? -1 : frac < 0 ? 1 : 0;
}

// Total order used for sorting, grouping and index keys:
// NULL < numbers < text < boxes. Integers and doubles compare by value.
inline int compare_values(const CellValue& a, const CellValue& b) {
    const int ca = value_class(a), cb = value_class(b);
    if (ca != cb) return ca < cb ? -1 : 1;
    const auto three = [](const auto& x, const auto& y) { return x < y ? -1 : y < x ? 1 : 0; };
    switch (ca) {
        case 0: return 0;
        case 1: {
            const auto* ia = std::get_if<int64_t>(&a);
            const auto* ib = std::get_if<int64_t>(&b);
            if (ia && ib) return three(*ia, *ib);
            if (ia) return compare_int_double(*ia, std::get<double>(b));
            if (ib) return -compare_int_double(*ib, std::get<double>(a));
            return three(std::get<double>(a), std::get<double>(b));
        }
        case 2: {
            const int c = std::get<std::string>(a).compare(std::get<std::string>(b));
            return c < 0 ? -1 : c > 0 ? 1 : 0;
        }
        default: {
            const BBox3D &x = std::get<BBox3D>(a), &y = std::get<BBox3D>(b);
            const double p[6] = {x.min_x, x.min_y, x.min_z, x.max_x, x.max_y, x.max_z};
            const double q[6] = {y.min_x, y.min_y, y.min_z, y.max_x, y.max_y, y.max_z};
            for (int i = 0; i < 6; ++i)
                if (p[i] != q[i]) return p[i] < q[i] ? -1 : 1;
            return 0;
        }
    }
}

// Orders rows column by column. A shorter row that matches so far comes first,
// which lets lower_bound find the first entry with a given key prefix.
struct RowLess {
    bool operator()(const Row& a, const Row& b) const {
        const size_t n = a.size() < b.size() ? a.size() : b.size();
        for (size_t i = 0; i < n; ++i)
            if (const int c = compare_values(a[i], b[i])) return c < 0;
        return a.size() < b.size();
    }
};

// Shortest decimal text that reads back as the same double; always shows a
// point or an exponent, so 2.0 stays distinguishable from the integer 2.
inline std::string double_text(double d) {
    if (std::isinf(d)) return d > 0 ? "Infinity" : "-Infinity";
    char buf[40];
    for (int digits = 15; digits <= 17; ++digits) {
        std::snprintf(buf, sizeof buf, "%.*g", digits, d);
        if (std::strtod(buf, nullptr) == d) break;
    }
    std::string s(buf);
    if (s.find_first_of(".en") == std::string::npos) s += ".0";
    return s;
}

inline std::string value_text(const CellValue& v) {
    switch (v.index()) {
        case 0: return "NULL";
        case 1: return std::to_string(std::get<int64_t>(v));
        case 2: return double_text(std::get<double>(v));
        case 3: return std::get<std::string>(v);
        default: {
            const BBox3D& b = std::get<BBox3D>(v);
            std::string s = "BBOX(";
            const double p[6] = {b.min_x, b.min_y, b.min_z, b.max_x, b.max_y, b.max_z};
            for (int i = 0; i < 6; ++i) s += (i ? ", " : "") + double_text(p[i]);
            return s + ")";
        }
    }
}

} // namespace briansdb::sql
