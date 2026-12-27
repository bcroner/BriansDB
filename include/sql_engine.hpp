#pragma once
#include "igdc.hpp"
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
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
};

using CellValue = std::variant<int64_t, double, std::string, BBox3D>;

struct ColumnDef {
    std::string name;
    ColType     type;
};

struct Table {
    std::string                         name;
    std::vector<ColumnDef>              columns;
    std::vector<std::vector<CellValue>> rows;

    [[nodiscard]] int column_index(std::string_view col_name) const {
        for (size_t i = 0; i < columns.size(); ++i) {
            if (columns[i].name == col_name) return static_cast<int>(i);
        }
        return -1;
    }

    [[nodiscard]] std::vector<uint8_t> compress_columnar_igdc() const {
        std::vector<uint8_t> raw;
        auto push_u32 = [&raw](uint32_t v) {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
            raw.insert(raw.end(), p, p + 4);
        };
        push_u32(static_cast<uint32_t>(rows.size()));
        push_u32(static_cast<uint32_t>(columns.size()));

        for (size_t c = 0; c < columns.size(); ++c) {
            raw.push_back(static_cast<uint8_t>(columns[c].type));
            for (const auto& r : rows) {
                const auto& cell = r[c];
                if (std::holds_alternative<int64_t>(cell)) {
                    int64_t v = std::get<int64_t>(cell);
                    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
                    raw.insert(raw.end(), p, p + 8);
                } else if (std::holds_alternative<double>(cell)) {
                    double v = std::get<double>(cell);
                    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
                    raw.insert(raw.end(), p, p + 8);
                } else if (std::holds_alternative<BBox3D>(cell)) {
                    BBox3D b = std::get<BBox3D>(cell);
                    const uint8_t* p = reinterpret_cast<const uint8_t*>(&b);
                    raw.insert(raw.end(), p, p + sizeof(BBox3D));
                } else {
                    const auto& s = std::get<std::string>(cell);
                    push_u32(static_cast<uint32_t>(s.size()));
                    raw.insert(raw.end(), s.begin(), s.end());
                }
            }
        }
        return igdc::compress(raw, igdc::StreamType::Database);
    }
};

struct QueryResult {
    std::vector<std::string>            headers;
    std::vector<std::vector<CellValue>> rows;
    std::string                         status_message;
};

class BriansSqlEngine {
public:
    QueryResult execute(std::string_view sql_raw);

    [[nodiscard]] const Table& get_table(const std::string& name) const {
        auto it = tables_.find(name);
        if (it == tables_.end()) throw std::runtime_error("Unknown table: " + name);
        return it->second;
    }

private:
    static std::string trim(std::string_view s) {
        size_t b = 0;
        while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) b++;
        size_t e = s.size();
        while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) e--;
        return std::string(s.substr(b, e - b));
    }

    static std::string to_upper(std::string_view s) {
        std::string out(s);
        for (char& ch : out) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
        return out;
    }

    static std::vector<std::string> split_csv(std::string_view s) {
        std::vector<std::string> parts;
        std::string cur;
        bool in_q = false;
        int depth = 0;
        for (char ch : s) {
            if (ch == '\'') { in_q = !in_q; cur.push_back(ch); }
            else if (!in_q && ch == '(') { depth++; cur.push_back(ch); }
            else if (!in_q && ch == ')') { depth--; cur.push_back(ch); }
            else if (!in_q && depth == 0 && ch == ',') { parts.push_back(trim(cur)); cur.clear(); }
            else cur.push_back(ch);
        }
        if (!trim(cur).empty()) parts.push_back(trim(cur));
        return parts;
    }

    static CellValue parse_literal(std::string_view tok, ColType expected) {
        std::string t = trim(tok);
        if (expected == ColType::Text) {
            return (t.size() >= 2 && t.front() == '\'' && t.back() == '\'') ? t.substr(1, t.size() - 2) : t;
        }
        if (expected == ColType::Int64)  return static_cast<int64_t>(std::stoll(t));
        if (expected == ColType::Double) return std::stod(t);
        size_t p1 = t.find('('), p2 = t.rfind(')');
        if (p1 == std::string::npos || p2 == std::string::npos || p2 <= p1) throw std::runtime_error("Bad BBOX");
        auto c = split_csv(std::string_view(t).substr(p1 + 1, p2 - p1 - 1));
        if (c.size() != 6) throw std::runtime_error("BBOX needs 6 coords");
        return BBox3D{std::stod(c[0]), std::stod(c[1]), std::stod(c[2]), std::stod(c[3]), std::stod(c[4]), std::stod(c[5])};
    }

    QueryResult exec_create_table(const std::string& sql) {
        size_t op = sql.find('('), cp = sql.rfind(')');
        if (op == std::string::npos || cp == std::string::npos || cp <= op) throw std::runtime_error("Bad CREATE TABLE");
        std::string tname = trim(std::string_view(sql).substr(13, op - 13));
        Table tbl{tname, {}, {}};
        for (const auto& spec : split_csv(std::string_view(sql).substr(op + 1, cp - op - 1))) {
            std::istringstream iss(spec);
            std::string cn, cts;
            iss >> cn >> cts;
            std::string ut = to_upper(cts);
            ColType ct = ColType::Text;
            if (ut == "INT" || ut == "INT64" || ut == "INTEGER") ct = ColType::Int64;
            else if (ut == "DOUBLE" || ut == "FLOAT" || ut == "REAL") ct = ColType::Double;
            else if (ut == "BBOX" || ut == "BBOX3D") ct = ColType::BBox3D;
            tbl.columns.push_back({cn, ct});
        }
        tables_[tname] = std::move(tbl);
        return {{}, {}, "CREATED TABLE " + tname};
    }

    QueryResult exec_insert(const std::string& sql) {
        size_t vp = to_upper(sql).find(" VALUES");
        if (vp == std::string::npos) throw std::runtime_error("INSERT missing VALUES");
        std::string tname = trim(std::string_view(sql).substr(12, vp - 12));
        auto it = tables_.find(tname);
        if (it == tables_.end()) throw std::runtime_error("Unknown table: " + tname);
        Table& tbl = it->second;
        size_t op = sql.find('(', vp), cp = sql.rfind(')');
        auto vals = split_csv(std::string_view(sql).substr(op + 1, cp - op - 1));
        if (vals.size() != tbl.columns.size()) throw std::runtime_error("Column count mismatch");
        std::vector<CellValue> row;
        for (size_t i = 0; i < vals.size(); ++i) row.push_back(parse_literal(vals[i], tbl.columns[i].type));
        tbl.rows.push_back(std::move(row));
        return {{}, {}, "INSERTED 1 ROW INTO " + tname};
    }

    static bool eval_where(const Table& tbl, const std::vector<CellValue>& row, std::string_view where_expr) {
        std::string w = trim(where_expr);
        if (w.empty()) return true;
        if (to_upper(w).starts_with("WITHIN_BBOX(")) {
            size_t cp = w.rfind(')');
            auto a = split_csv(std::string_view(w).substr(12, cp - 12));
            if (a.size() != 7) throw std::runtime_error("WITHIN_BBOX requires 7 args");
            int cidx = tbl.column_index(a[0]);
            if (cidx < 0 || !std::holds_alternative<BBox3D>(row[cidx])) return false;
            BBox3D q{std::stod(a[1]), std::stod(a[2]), std::stod(a[3]), std::stod(a[4]), std::stod(a[5]), std::stod(a[6])};
            return std::get<BBox3D>(row[cidx]).intersects(q);
        }
        const char* ops[] = {"<=", ">=", "!=", "=", "<", ">"};
        for (const char* op : ops) {
            size_t pos = w.find(op);
            if (pos != std::string::npos) {
                std::string col = trim(std::string_view(w).substr(0, pos));
                std::string rhs_s = trim(std::string_view(w).substr(pos + std::strlen(op)));
                int cidx = tbl.column_index(col);
                if (cidx < 0) throw std::runtime_error("Unknown column: " + col);
                CellValue rhs = parse_literal(rhs_s, tbl.columns[cidx].type);
                const CellValue& lhs = row[cidx];
                std::string_view sv(op);
                if (std::holds_alternative<int64_t>(lhs)) {
                    int64_t x = std::get<int64_t>(lhs), y = std::get<int64_t>(rhs);
                    if (sv == "=") return x == y;
                    if (sv == "!=") return x != y;
                    if (sv == "<") return x < y;
                    if (sv == ">") return x > y;
                    if (sv == "<=") return x <= y;
                    if (sv == ">=") return x >= y;
                } else if (std::holds_alternative<double>(lhs)) {
                    double x = std::get<double>(lhs), y = std::get<double>(rhs);
                    if (sv == "=") return x == y;
                    if (sv == "!=") return x != y;
                    if (sv == "<") return x < y;
                    if (sv == ">") return x > y;
                    if (sv == "<=") return x <= y;
                    if (sv == ">=") return x >= y;
                } else if (std::holds_alternative<std::string>(lhs)) {
                    const auto& x = std::get<std::string>(lhs);
                    const auto& y = std::get<std::string>(rhs);
                    if (sv == "=") return x == y;
                    if (sv == "!=") return x != y;
                }
            }
        }
        return true;
    }

    QueryResult exec_select(const std::string& sql) {
        std::string upper = to_upper(sql);
        size_t fp = upper.find(" FROM ");
        if (fp == std::string::npos) throw std::runtime_error("SELECT missing FROM");
        std::string proj = trim(std::string_view(sql).substr(7, fp - 7));
        size_t wp = upper.find(" WHERE ", fp + 6);
        size_t lp = upper.find(" LIMIT ", fp + 6);
        std::string tname = trim(std::string_view(sql).substr(fp + 6, std::min(wp, lp) - (fp + 6)));
        const Table& tbl = get_table(tname);

        std::string wexpr;
        if (wp != std::string::npos) {
            size_t we = (lp != std::string::npos && lp > wp) ? lp : sql.size();
            wexpr = trim(std::string_view(sql).substr(wp + 7, we - (wp + 7)));
        }
        size_t lim = (lp != std::string::npos) ? static_cast<size_t>(std::stoull(trim(std::string_view(sql).substr(lp + 7)))) : SIZE_MAX;

        std::vector<int> pidx;
        QueryResult res;
        if (proj == "*") {
            for (size_t i = 0; i < tbl.columns.size(); ++i) {
                pidx.push_back(static_cast<int>(i));
                res.headers.push_back(tbl.columns[i].name);
            }
        } else {
            for (const auto& c : split_csv(proj)) {
                int idx = tbl.column_index(c);
                if (idx < 0) throw std::runtime_error("Unknown column: " + c);
                pidx.push_back(idx);
                res.headers.push_back(c);
            }
        }
        for (const auto& r : tbl.rows) {
            if (res.rows.size() >= lim) break;
            if (!eval_where(tbl, r, wexpr)) continue;
            std::vector<CellValue> out_r;
            for (int idx : pidx) out_r.push_back(r[idx]);
            res.rows.push_back(std::move(out_r));
        }
        res.status_message = "SELECTED " + std::to_string(res.rows.size()) + " ROW(S)";
        return res;
    }

    std::unordered_map<std::string, Table> tables_;
};

inline QueryResult BriansSqlEngine::execute(std::string_view sql_raw) {
    std::string sql = trim(sql_raw);
    if (!sql.empty() && sql.back() == ';') sql.pop_back();
    sql = trim(sql);
    std::string upper = to_upper(sql);
    if (upper.starts_with("CREATE TABLE ")) return exec_create_table(sql);
    if (upper.starts_with("INSERT INTO "))  return exec_insert(sql);
    if (upper.starts_with("SELECT "))       return exec_select(sql);
    throw std::runtime_error("Unsupported SQL statement: " + sql);
}

} // namespace briansdb::sql
