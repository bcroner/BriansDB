#pragma once
// The SQL executor: tables in memory, indexes, joins, grouping, transactions.
// database.hpp adds the file, the journal and the media records.

#include "igdc.hpp"
#include "sql_parser.hpp"
#include "sql_table.hpp"
#include "sql_value.hpp"
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace briansdb::sql {

struct QueryResult {
    std::vector<std::string> headers;
    std::vector<Row>         rows;
    std::string              status_message;
    uint64_t                 rows_examined = 0;   // rows read from the tables, for judging index use
};

class BriansSqlEngine {
public:
    // Runs one or more statements separated by ';' and returns the last result.
    // Each statement takes effect completely or not at all.
    QueryResult execute(std::string_view sql) {
        QueryResult last;
        for (const Statement& st : Parser::parse(sql)) last = execute(st);
        return last;
    }

    QueryResult execute(const Statement& st) {
        examined_ = 0;
        QueryResult r = run(st);
        r.rows_examined = examined_;
        return r;
    }

    [[nodiscard]] const Table& get_table(const std::string& name) const { return *lookup(name); }
    [[nodiscard]] bool in_transaction() const { return snapshot_.has_value(); }

    // Names in lower case -> tables. A table is copied only when it changes
    // while a transaction still holds the earlier version.
    using Tables = std::map<std::string, std::shared_ptr<Table>>;
    [[nodiscard]] const Tables& tables() const { return tables_; }
    void set_tables(Tables t) { tables_ = std::move(t); snapshot_.reset(); }

    // Extra read-only tables, by lower-case name and arguments (database.hpp: media, similar).
    using TableSource = std::function<std::shared_ptr<const Table>(const std::string&, const std::vector<CellValue>&)>;
    void set_table_source(TableSource f, std::set<std::string> reserved_names) {
        source_ = std::move(f);
        reserved_ = std::move(reserved_names);
    }

    // COPY reads and writes files; switch it off when the SQL text is not trusted.
    void set_file_access(bool on) { files_ = on; }
    [[nodiscard]] bool file_access() const { return files_; }

    // True if the last statement read something other than its own text and the
    // tables (a file, a media record), so repeating the text may not repeat the result.
    [[nodiscard]] bool used_outside_data() const { return outside_; }

private:
    using RowPtr = const Row*;
    using Tuple = std::vector<RowPtr>;    // one row per source; nullptr: the NULL row of a LEFT JOIN

    Tables tables_;
    std::optional<Tables> snapshot_;
    TableSource source_;
    std::set<std::string> reserved_;
    bool files_ = true, outside_ = false;
    uint64_t examined_ = 0;

    // ---------------- tables ----------------

    std::shared_ptr<Table> lookup(const std::string& name) const {
        const auto it = tables_.find(to_lower(name));
        if (it == tables_.end()) throw SqlError("Unknown table: " + name);
        return it->second;
    }
    // The table for changing: copied first if a transaction snapshot shares it.
    Table& writable(const std::string& name) {
        const auto it = tables_.find(to_lower(name));
        if (it == tables_.end()) {
            if (reserved_.count(to_lower(name))) throw SqlError(name + " cannot be changed this way");
            throw SqlError("Unknown table: " + name);
        }
        if (it->second.use_count() > 1) it->second = std::make_shared<Table>(*it->second);
        return *it->second;
    }
    void check_new_name(const std::string& name) const {
        if (reserved_.count(to_lower(name))) throw SqlError("The name " + name + " is reserved");
        if (tables_.count(to_lower(name))) throw SqlError("Table already exists: " + name);
    }
    static int need_column(const Table& t, const std::string& c) {
        const int i = t.column_index(c);
        if (i < 0) throw SqlError("Unknown column: " + c);
        return i;
    }

    static QueryResult done(std::string msg) {
        QueryResult r;
        r.status_message = std::move(msg);
        return r;
    }
    static std::string count_rows(const char* verb, size_t n, const std::string& tail = {}) {
        return std::string(verb) + " " + std::to_string(n) + (n == 1 ? " ROW" : " ROWS") + tail;
    }

    // ---------------- values ----------------

    // The value as a column of the given type stores it, or an error.
    static CellValue coerce(CellValue v, ColType type, const std::string& col) {
        if (is_null(v)) return v;
        switch (type) {
            case ColType::Int64:
                if (std::holds_alternative<int64_t>(v)) return v;
                if (const auto* d = std::get_if<double>(&v))
                    if (*d >= -9223372036854775808.0 && *d < 9223372036854775808.0 && std::trunc(*d) == *d)
                        return static_cast<int64_t>(*d);
                break;
            case ColType::Double:
                if (std::holds_alternative<double>(v)) return v;
                if (const auto* i = std::get_if<int64_t>(&v)) return static_cast<double>(*i);
                break;
            case ColType::Text:
                if (std::holds_alternative<std::string>(v)) return v;
                break;
            case ColType::BBox3D:
                if (std::holds_alternative<BBox3D>(v)) return v;
                break;
        }
        throw SqlError("Column " + col + " is " + type_name(type) + " and cannot hold " +
                       (std::holds_alternative<std::string>(v) ? "'" + value_text(v) + "'" : value_text(v)));
    }

    static CellValue cast(const CellValue& v, ColType type) {
        if (is_null(v)) return v;
        if (type == ColType::Text) return value_text(v);
        if (const auto* s = std::get_if<std::string>(&v)) {
            if (type != ColType::BBox3D) return parse_number(*s, type);
        } else if (type == ColType::Int64 && std::holds_alternative<double>(v)) {
            const double d = std::trunc(std::get<double>(v));
            if (!(d >= -9223372036854775808.0 && d < 9223372036854775808.0)) throw SqlError("Integer out of range: " + value_text(v));
            return static_cast<int64_t>(d);
        }
        return coerce(v, type, "(CAST)");
    }

    static CellValue parse_number(const std::string& text, ColType type) {
        size_t b = text.find_first_not_of(" \t\r\n"), e = text.find_last_not_of(" \t\r\n");
        const std::string s = b == std::string::npos ? "" : text.substr(b, e - b + 1);
        const bool neg = !s.empty() && s[0] == '-';
        const size_t start = !s.empty() && (s[0] == '-' || s[0] == '+') ? 1 : 0;
        if (type == ColType::Int64) {
            const uint64_t limit = neg ? uint64_t(1) << 63 : uint64_t(INT64_MAX);
            uint64_t v = 0;
            bool ok = s.size() > start;
            for (size_t i = start; ok && i < s.size(); ++i) {
                const auto digit = static_cast<uint64_t>(static_cast<unsigned char>(s[i]) - '0');
                ok = digit <= 9 && v <= (limit - digit) / 10;
                v = v * 10 + digit;
            }
            if (ok) return static_cast<int64_t>(neg ? 0 - v : v);
        } else if (s.size() > start && (std::isdigit(static_cast<unsigned char>(s[start])) || s[start] == '.') &&
                   s.find_first_of("xXpP") == std::string::npos) {
            char* end = nullptr;
            const double d = std::strtod(s.c_str(), &end);
            if (end == s.c_str() + s.size() && std::isfinite(d)) return d;
        }
        throw SqlError("Not a valid " + std::string(type_name(type)) + ": '" + text + "'");
    }

    // SQL truth: 1 true, 0 false, -1 unknown.
    static int truth(const CellValue& v) {
        if (is_null(v)) return -1;
        if (const auto* i = std::get_if<int64_t>(&v)) return *i != 0;
        if (const auto* d = std::get_if<double>(&v)) return *d != 0.0;
        throw SqlError("Expected a condition, found " + value_text(v));
    }
    static CellValue from_truth(int t) { return t < 0 ? CellValue{} : CellValue{int64_t(t)}; }

    static int compare_checked(const CellValue& a, const CellValue& b) {
        if (value_class(a) != value_class(b))
            throw SqlError("Cannot compare " + value_text(a) + " with " + value_text(b) + ": different types");
        return compare_values(a, b);
    }

    static double as_double(const CellValue& v, const char* where) {
        if (const auto* i = std::get_if<int64_t>(&v)) return static_cast<double>(*i);
        if (const auto* d = std::get_if<double>(&v)) return *d;
        throw SqlError(std::string(where) + " needs a number, found " + value_text(v));
    }
    static CellValue finite(double d) { return std::isnan(d) ? CellValue{} : CellValue{d}; }

    static int64_t checked_add(int64_t a, int64_t b) {
        if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) throw SqlError("Integer overflow");
        return a + b;
    }
    static int64_t checked_mul(int64_t a, int64_t b) {
        if (a == 0 || b == 0) return 0;
        const bool over = a > 0 ? (b > 0 ? a > INT64_MAX / b : b < INT64_MIN / a)
                                : (b > 0 ? a < INT64_MIN / b : b < INT64_MAX / a);
        if (over) throw SqlError("Integer overflow");
        return a * b;
    }

    static CellValue arithmetic(const std::string& op, const CellValue& a, const CellValue& b) {
        if (is_null(a) || is_null(b)) return {};
        const auto *ia = std::get_if<int64_t>(&a), *ib = std::get_if<int64_t>(&b);
        const char o = op[0];
        if (ia && ib) {
            switch (o) {
                case '+': return checked_add(*ia, *ib);
                case '-':
                    if ((*ib < 0 && *ia > INT64_MAX + *ib) || (*ib > 0 && *ia < INT64_MIN + *ib)) throw SqlError("Integer overflow");
                    return *ia - *ib;
                case '*': return checked_mul(*ia, *ib);
                default:
                    if (*ib == 0) throw SqlError("Division by zero");
                    if (*ib == -1) {
                        if (o == '%') return int64_t(0);
                        if (*ia == INT64_MIN) throw SqlError("Integer overflow");
                    }
                    return o == '/' ? *ia / *ib : *ia % *ib;
            }
        }
        const double x = as_double(a, op.c_str()), y = as_double(b, op.c_str());
        if (o == '+') return finite(x + y);
        if (o == '-') return finite(x - y);
        if (o == '*') return finite(x * y);
        if (y == 0.0) throw SqlError("Division by zero");
        return finite(o == '/' ? x / y : std::fmod(x, y));
    }

    // LIKE: % any run, _ one character; ASCII letters match in either case.
    static bool like(std::string_view s, std::string_view p) {
        const auto lower = [](char c) { return c >= 'A' && c <= 'Z' ? char(c + 32) : c; };
        const auto next = [](std::string_view t, size_t i) {
            for (++i; i < t.size() && (static_cast<unsigned char>(t[i]) & 0xC0) == 0x80; ++i) {}
            return i;
        };
        size_t i = 0, j = 0, star = std::string_view::npos, mark = 0;
        while (i < s.size()) {
            if (j < p.size() && p[j] == '%') { star = ++j; mark = i; }
            else if (j < p.size() && p[j] == '_') { i = next(s, i); ++j; }
            else if (j < p.size() && lower(p[j]) == lower(s[i])) { ++i; ++j; }
            else if (star != std::string_view::npos) { mark = next(s, mark); i = mark; j = star; }
            else return false;
        }
        while (j < p.size() && p[j] == '%') ++j;
        return j == p.size();
    }

    // Byte offsets where each character of UTF-8 text starts, plus the end.
    static std::vector<size_t> characters(const std::string& s) {
        std::vector<size_t> at;
        for (size_t i = 0; i < s.size(); ++i)
            if ((static_cast<unsigned char>(s[i]) & 0xC0) != 0x80) at.push_back(i);
        at.push_back(s.size());
        return at;
    }

    static BBox3D make_box(const std::vector<CellValue>& a, size_t from) {
        double c[6];
        for (size_t i = 0; i < 6; ++i) c[i] = as_double(a[from + i], "BBOX");
        for (size_t i = 0; i < 3; ++i)
            if (c[i] > c[i + 3]) throw SqlError("BBOX minimum is larger than its maximum");
        return {c[0], c[1], c[2], c[3], c[4], c[5]};
    }

    static const BBox3D& as_box(const CellValue& v, const std::string& fn) {
        if (const auto* b = std::get_if<BBox3D>(&v)) return *b;
        throw SqlError(fn + " needs a BBOX, found " + value_text(v));
    }

    static bool is_aggregate(const std::string& f, size_t n_args) {
        return f == "COUNT" || f == "SUM" || f == "AVG" || ((f == "MIN" || f == "MAX") && n_args == 1);
    }

    static CellValue call(const std::string& f, const std::vector<CellValue>& a) {
        const auto want = [&](size_t lo, size_t hi) {
            if (a.size() < lo || a.size() > hi) throw SqlError("Wrong number of arguments for " + f);
        };
        if (f == "COALESCE") {
            want(1, SIZE_MAX);
            for (const auto& v : a) if (!is_null(v)) return v;
            return {};
        }
        if (f == "NULLIF") {
            want(2, 2);
            return !is_null(a[0]) && !is_null(a[1]) && compare_checked(a[0], a[1]) == 0 ? CellValue{} : a[0];
        }
        static const std::map<std::string, std::pair<size_t, size_t>> known = {
            {"ABS", {1, 1}}, {"ROUND", {1, 2}}, {"LENGTH", {1, 1}}, {"UPPER", {1, 1}}, {"LOWER", {1, 1}}, {"TRIM", {1, 1}},
            {"SUBSTR", {2, 3}}, {"SUBSTRING", {2, 3}}, {"SQRT", {1, 1}}, {"FLOOR", {1, 1}}, {"CEIL", {1, 1}},
            {"MIN", {2, SIZE_MAX}}, {"MAX", {2, SIZE_MAX}},
            {"BBOX", {6, 6}}, {"WITHIN_BBOX", {7, 7}}, {"BBOX_INTERSECTS", {2, 2}}, {"BBOX_CONTAINS", {2, 2}}, {"BBOX_VOLUME", {1, 1}}};
        const auto k = known.find(f);
        if (k == known.end()) throw SqlError("Unknown function: " + f);
        want(k->second.first, k->second.second);
        for (const auto& v : a) if (is_null(v)) return {};

        const auto text = [&](size_t i) -> const std::string& {
            if (const auto* s = std::get_if<std::string>(&a[i])) return *s;
            throw SqlError(f + " needs text, found " + value_text(a[i]));
        };
        const auto integer = [&](size_t i) {
            if (const auto* v = std::get_if<int64_t>(&a[i])) return *v;
            throw SqlError(f + " needs a whole number, found " + value_text(a[i]));
        };
        if (f == "ABS") {
            if (const auto* i = std::get_if<int64_t>(&a[0])) {
                if (*i == INT64_MIN) throw SqlError("Integer overflow");
                return *i < 0 ? -*i : *i;
            }
            return std::fabs(as_double(a[0], "ABS"));
        }
        if (f == "ROUND") {
            if (std::holds_alternative<int64_t>(a[0]) && (a.size() == 1 || integer(1) >= 0)) return static_cast<double>(std::get<int64_t>(a[0]));
            const double x = as_double(a[0], "ROUND");
            const int64_t digits = a.size() == 2 ? integer(1) : 0;
            if (digits > 15 || std::isinf(x)) return x;
            const double scale = std::pow(10.0, static_cast<double>(std::max<int64_t>(digits, -300)));
            const double r = std::round(x * scale) / scale;
            return std::isfinite(r) ? r : x;
        }
        if (f == "SQRT") {
            const double x = as_double(a[0], "SQRT");
            if (x < 0) throw SqlError("SQRT of a negative number");
            return std::sqrt(x);
        }
        if (f == "FLOOR" || f == "CEIL") {
            if (std::holds_alternative<int64_t>(a[0])) return a[0];
            const double x = as_double(a[0], f.c_str());
            return f == "FLOOR" ? std::floor(x) : std::ceil(x);
        }
        if (f == "MIN" || f == "MAX") {
            size_t best = 0;
            for (size_t i = 1; i < a.size(); ++i) {
                const int c = compare_checked(a[i], a[best]);
                if (f == "MIN" ? c < 0 : c > 0) best = i;
            }
            return a[best];
        }
        if (f == "LENGTH") return static_cast<int64_t>(characters(text(0)).size() - 1);
        if (f == "UPPER") return to_upper_ascii(text(0), true);
        if (f == "LOWER") return to_upper_ascii(text(0), false);
        if (f == "TRIM") {
            const std::string& s = text(0);
            const size_t b = s.find_first_not_of(' ');
            return b == std::string::npos ? std::string() : s.substr(b, s.find_last_not_of(' ') - b + 1);
        }
        if (f == "SUBSTR" || f == "SUBSTRING") {   // first character is 1; a negative start counts from the end
            const std::string& s = text(0);
            const auto at = characters(s);
            const auto n = static_cast<int64_t>(at.size() - 1);
            int64_t start = integer(1), len = a.size() == 3 ? integer(2) : INT64_MAX;
            if (len < 0) throw SqlError(f + " length is negative");
            if (start < 0) start = start < -n ? 1 : n + start + 1;
            start = std::min(start, n + 1);
            len = std::min(len, n + 1);
            const int64_t b = std::max<int64_t>(start, 1), e = std::min(start + len, n + 1);
            if (b >= e) return std::string();
            return s.substr(at[size_t(b - 1)], at[size_t(e - 1)] - at[size_t(b - 1)]);
        }
        if (f == "BBOX") return make_box(a, 0);
        if (f == "WITHIN_BBOX") return int64_t(as_box(a[0], f).intersects(make_box(a, 1)));
        if (f == "BBOX_INTERSECTS") return int64_t(as_box(a[0], f).intersects(as_box(a[1], f)));
        if (f == "BBOX_CONTAINS") return int64_t(as_box(a[0], f).contains(as_box(a[1], f)));
        return as_box(a[0], f).volume();
    }

    static std::string to_upper_ascii(std::string s, bool up) {
        for (char& c : s) {
            if (up && c >= 'a' && c <= 'z') c = char(c - 32);
            if (!up && c >= 'A' && c <= 'Z') c = char(c + 32);
        }
        return s;
    }

    // ---------------- evaluation ----------------

    struct Env {
        const Tuple* rows = nullptr;
        const std::vector<CellValue>* aggs = nullptr;
    };

    static CellValue eval(const Expr& e, const Env& env) {
        using K = Expr::Kind;
        if (e.agg >= 0) return (*env.aggs)[size_t(e.agg)];
        switch (e.kind) {
            case K::Literal: case K::Subquery: case K::Exists: return e.value;
            case K::Column: {
                const RowPtr r = (*env.rows)[size_t(e.src)];
                return r ? (*r)[size_t(e.col)] : CellValue{};
            }
            case K::Unary: {
                const CellValue v = eval(*e.args[0], env);
                if (e.op == "NOT") { const int t = truth(v); return from_truth(t < 0 ? t : !t); }
                if (is_null(v)) return v;
                if (const auto* i = std::get_if<int64_t>(&v)) {
                    if (*i == INT64_MIN) throw SqlError("Integer overflow");
                    return -*i;
                }
                return -as_double(v, "-");
            }
            case K::Binary: return eval_binary(e, env);
            case K::Func: {
                std::vector<CellValue> a;
                a.reserve(e.args.size());
                for (const auto& x : e.args) a.push_back(eval(*x, env));
                return call(e.name, a);
            }
            case K::IsNull: return int64_t(is_null(eval(*e.args[0], env)) != e.negated);
            case K::In: {
                const CellValue v = eval(*e.args[0], env);
                int t = 0;
                if (e.in_ready) {
                    if (is_null(v)) t = e.in_set->empty() && !e.in_has_null ? 0 : -1;
                    else {
                        if (e.in_class && value_class(v) != e.in_class) compare_checked(v, e.in_set->begin()->front());
                        t = e.in_set->count(Row{v}) ? 1 : e.in_has_null ? -1 : 0;
                    }
                } else {
                    for (size_t i = 1; i < e.args.size() && t != 1; ++i) {
                        const CellValue x = eval(*e.args[i], env);
                        if (is_null(v) || is_null(x)) t = -1;
                        else if (compare_checked(v, x) == 0) t = 1;
                    }
                }
                return from_truth(t < 0 ? t : t != int(e.negated));
            }
            case K::Between: {
                const CellValue v = eval(*e.args[0], env), lo = eval(*e.args[1], env), hi = eval(*e.args[2], env);
                const int a = is_null(v) || is_null(lo) ? -1 : compare_checked(v, lo) >= 0;
                const int b = is_null(v) || is_null(hi) ? -1 : compare_checked(v, hi) <= 0;
                const int t = a == 0 || b == 0 ? 0 : a < 0 || b < 0 ? -1 : 1;
                return from_truth(t < 0 ? t : t != int(e.negated));
            }
            case K::Like: {
                const CellValue v = eval(*e.args[0], env), p = eval(*e.args[1], env);
                if (is_null(v) || is_null(p)) return {};
                const auto *s = std::get_if<std::string>(&v), *q = std::get_if<std::string>(&p);
                if (!s || !q) throw SqlError("LIKE needs text");
                return int64_t(like(*s, *q) != e.negated);
            }
            case K::Case: {
                size_t i = e.has_operand ? 1 : 0;
                const CellValue subject = e.has_operand ? eval(*e.args[0], env) : CellValue{};
                const size_t pairs_end = e.args.size() - (e.has_else ? 1 : 0);
                for (; i + 1 < pairs_end; i += 2) {
                    const CellValue w = eval(*e.args[i], env);
                    const bool hit = e.has_operand ? !is_null(subject) && !is_null(w) && compare_checked(subject, w) == 0 : truth(w) == 1;
                    if (hit) return eval(*e.args[i + 1], env);
                }
                return e.has_else ? eval(*e.args.back(), env) : CellValue{};
            }
            case K::Cast: return cast(eval(*e.args[0], env), e.cast_to);
        }
        return {};
    }

    static CellValue eval_binary(const Expr& e, const Env& env) {
        const std::string& op = e.op;
        if (op == "AND" || op == "OR") {
            const int stop = op == "OR";    // the value that decides the result on its own
            const int a = truth(eval(*e.args[0], env));
            if (a == stop) return int64_t(stop);
            const int b = truth(eval(*e.args[1], env));
            if (b == stop) return int64_t(stop);
            return from_truth(a < 0 || b < 0 ? -1 : !stop);
        }
        const CellValue a = eval(*e.args[0], env), b = eval(*e.args[1], env);
        if (op == "||") {
            if (is_null(a) || is_null(b)) return {};
            return value_text(a) + value_text(b);
        }
        if (op[0] == '=' || op[0] == '!' || op[0] == '<' || op[0] == '>') {
            if (is_null(a) || is_null(b)) return {};
            const int c = compare_checked(a, b);
            if (op == "=") return int64_t(c == 0);
            if (op == "!=") return int64_t(c != 0);
            if (op == "<") return int64_t(c < 0);
            if (op == "<=") return int64_t(c <= 0);
            if (op == ">") return int64_t(c > 0);
            return int64_t(c >= 0);
        }
        return arithmetic(op, a, b);
    }

    // ---------------- binding ----------------

    struct Source {
        std::string alias;
        std::shared_ptr<const Table> table;
        FromItem::Join join = FromItem::Join::First;
        ExprPtr on;
    };

    struct Scope {
        const std::vector<Source>* sources = nullptr;
        size_t visible = 0;                       // sources [0, visible) may be named
        std::vector<Expr*>* aggregates = nullptr; // where aggregates are collected; null: not allowed here
    };

    void bind(Expr& e, const Scope& sc) {
        using K = Expr::Kind;
        if (e.kind == K::Column) {
            if (e.src >= 0) return;
            for (size_t s = 0; s < sc.visible; ++s) {
                const Source& src = (*sc.sources)[s];
                if (!e.table.empty() && !same_name(src.alias, e.table)) continue;
                const int c = src.table->column_index(e.name);
                if (c < 0) continue;
                if (e.src >= 0) throw SqlError("Column name is ambiguous: " + e.name);
                e.src = int(s);
                e.col = c;
            }
            if (e.src < 0) throw SqlError("Unknown column: " + (e.table.empty() ? "" : e.table + ".") + e.name);
            return;
        }
        if (e.kind == K::Subquery || e.kind == K::Exists) {
            const QueryResult r = select(*e.sub);
            if (e.kind == K::Exists) { e.value = int64_t(!r.rows.empty()); return; }
            if (r.headers.size() != 1) throw SqlError("A subquery used as a value must return one column");
            if (r.rows.size() > 1) throw SqlError("A subquery used as a value returned more than one row");
            e.value = r.rows.empty() ? CellValue{} : r.rows[0][0];
            return;
        }
        if (e.kind == K::Func && is_aggregate(e.name, e.star ? 1 : e.args.size())) {
            if (!sc.aggregates) throw SqlError(e.name + " is not allowed here");
            if (e.star ? e.name != "COUNT" : e.args.size() != 1) throw SqlError("Wrong arguments for " + e.name);
            Scope inner = sc;
            inner.aggregates = nullptr;           // no aggregate inside an aggregate
            for (auto& a : e.args) bind(*a, inner);
            e.agg = int(sc.aggregates->size());
            sc.aggregates->push_back(&e);
            return;
        }
        if (e.kind == K::Func && (e.star || e.distinct)) throw SqlError("Wrong arguments for " + e.name);
        for (auto& a : e.args) bind(*a, sc);
        if (e.kind == K::In) {
            const bool fixed = e.sub || std::all_of(e.args.begin() + 1, e.args.end(), [](const auto& a) { return a->kind == K::Literal; });
            if (!fixed) return;
            std::vector<CellValue> list;
            if (e.sub) {
                const QueryResult r = select(*e.sub);
                if (r.headers.size() != 1) throw SqlError("A subquery used with IN must return one column");
                for (const Row& row : r.rows) list.push_back(row[0]);
            } else {
                for (size_t i = 1; i < e.args.size(); ++i) list.push_back(e.args[i]->value);
            }
            e.in_set = std::make_shared<std::set<Row, RowLess>>();
            for (auto& v : list) {
                if (is_null(v)) { e.in_has_null = true; continue; }
                const int c = value_class(v);
                if (e.in_class && c != e.in_class) throw SqlError("The IN list mixes different types");
                e.in_class = c;
                e.in_set->insert(Row{std::move(v)});
            }
            e.in_ready = true;
        }
    }

    // A value that does not depend on any row (LIMIT, DEFAULT, table arguments).
    CellValue constant(Expr& e) {
        bind(e, Scope{});
        return eval(e, Env{});
    }

    static void collect_sources(const Expr& e, std::set<int>& out) {
        if (e.kind == Expr::Kind::Column) out.insert(e.src);
        for (const auto& a : e.args) collect_sources(*a, out);
    }
    static int last_source(const Expr& e) {
        std::set<int> s;
        collect_sources(e, s);
        return s.empty() ? -1 : *s.rbegin();
    }
    static void split_and(const ExprPtr& e, std::vector<ExprPtr>& out) {
        if (!e) return;
        if (e->kind == Expr::Kind::Binary && e->op == "AND") {
            split_and(e->args[0], out);
            split_and(e->args[1], out);
        } else {
            out.push_back(e);
        }
    }

    static bool same_expr(const Expr& a, const Expr& b) {
        if (a.kind != b.kind || a.op != b.op || a.negated != b.negated || a.star != b.star || a.distinct != b.distinct ||
            a.args.size() != b.args.size() || a.sub != b.sub || a.has_else != b.has_else || a.has_operand != b.has_operand)
            return false;
        if (a.kind == Expr::Kind::Column) return a.src == b.src && a.col == b.col;
        if (a.kind == Expr::Kind::Func && a.name != b.name) return false;
        if (a.kind == Expr::Kind::Cast && a.cast_to != b.cast_to) return false;
        if (a.kind == Expr::Kind::Literal && (a.value.index() != b.value.index() || compare_values(a.value, b.value) != 0)) return false;
        for (size_t i = 0; i < a.args.size(); ++i)
            if (!same_expr(*a.args[i], *b.args[i])) return false;
        return true;
    }

    // With grouping, a column outside an aggregate must be one of the grouped ones.
    static void check_grouped(const Expr& e, const std::vector<ExprPtr>& groups) {
        if (e.agg >= 0) return;
        for (const auto& g : groups) if (same_expr(e, *g)) return;
        if (e.kind == Expr::Kind::Column) throw SqlError("Column " + e.name + " must be in GROUP BY or inside an aggregate");
        for (const auto& a : e.args) check_grouped(*a, groups);
    }

    // ---------------- choosing rows ----------------

    // How to find the candidate rows of one source without reading all of them.
    struct Access {
        const Index* index = nullptr;
        std::vector<ExprPtr> equal;               // values for the first index columns
        ExprPtr low, high;                        // or bounds on the first index column
        bool low_open = false, high_open = false;
        ExprPtr box;                              // or a box to intersect
        std::vector<ExprPtr> box_args;            // WITHIN_BBOX(col, 6 numbers)
        int hash_col = -1;                        // or a temporary index on this column (joins)
        ExprPtr hash_value;
    };

    struct Level {
        std::vector<ExprPtr> match;               // decides whether a row joins
        std::vector<ExprPtr> filter;              // applied after a LEFT JOIN's NULL row is added
        Access access;
        std::multimap<Row, size_t, RowLess> built;
        bool is_built = false;
    };

    static const char* flipped(const std::string& op) {
        return op == "<" ? ">" : op == "<=" ? ">=" : op == ">" ? "<" : op == ">=" ? "<=" : "=";
    }

    static Access choose_access(const Table& t, int src, const std::vector<ExprPtr>& conds) {
        using K = Expr::Kind;
        std::map<int, ExprPtr> eq;
        struct Bound { ExprPtr low, high; bool low_open = false, high_open = false; };
        std::map<int, Bound> range;
        Access a;
        const auto is_col = [&](const Expr& e) { return e.kind == K::Column && e.src == src; };
        const auto earlier = [&](const Expr& e) { return last_source(e) < src; };
        const auto spatial = [&](int col) -> const Index* {
            for (const Index& ix : t.indexes) if (ix.spatial && ix.cols[0] == col) return &ix;
            return nullptr;
        };
        for (const auto& c : conds) {
            if (c->kind == K::Binary && c->op != "!=" && (c->op[0] == '=' || c->op[0] == '<' || c->op[0] == '>')) {
                for (int side = 0; side < 2; ++side) {
                    const Expr& col = *c->args[size_t(side)];
                    const ExprPtr& val = c->args[size_t(1 - side)];
                    if (!is_col(col) || !earlier(*val)) continue;
                    const std::string op = side == 0 ? c->op : flipped(c->op);
                    if (op == "=") { eq.emplace(col.col, val); continue; }
                    Bound& b = range[col.col];
                    if (op[0] == '>' && !b.low) { b.low = val; b.low_open = op == ">"; }
                    if (op[0] == '<' && !b.high) { b.high = val; b.high_open = op == "<"; }
                }
            } else if (c->kind == K::Between && !c->negated && is_col(*c->args[0]) && earlier(*c->args[1]) && earlier(*c->args[2])) {
                Bound& b = range[c->args[0]->col];
                if (!b.low && !b.high) { b.low = c->args[1]; b.high = c->args[2]; }
            } else if (c->kind == K::Func && c->name == "WITHIN_BBOX" && c->args.size() == 7 && is_col(*c->args[0])) {
                const bool ok = std::all_of(c->args.begin() + 1, c->args.end(), [&](const auto& x) { return earlier(*x); });
                if (const Index* ix = spatial(c->args[0]->col); ok && ix && !a.index) {
                    a.index = ix;
                    a.box_args.assign(c->args.begin() + 1, c->args.end());
                }
            } else if (c->kind == K::Func && c->name == "BBOX_INTERSECTS" && c->args.size() == 2) {
                for (int side = 0; side < 2; ++side) {
                    const Expr& col = *c->args[size_t(side)];
                    if (!is_col(col) || !earlier(*c->args[size_t(1 - side)])) continue;
                    if (const Index* ix = spatial(col.col); ix && !a.index) { a.index = ix; a.box = c->args[size_t(1 - side)]; }
                }
            }
        }
        // Prefer a full match on a unique key, then the longest equal prefix, then a box, then a range.
        const Index* best = nullptr;
        size_t best_score = 0;
        for (const Index& ix : t.indexes) {
            if (ix.spatial) continue;
            size_t n = 0;
            while (n < ix.cols.size() && eq.count(ix.cols[n])) ++n;
            const size_t score = n * 2 + (ix.unique && n == ix.cols.size() ? 100 : 0);
            if (n && score > best_score) { best_score = score; best = &ix; }
        }
        if (best) {
            Access r;
            r.index = best;
            for (int c : best->cols) {
                const auto it = eq.find(c);
                if (it == eq.end()) break;
                r.equal.push_back(it->second);
            }
            return r;
        }
        if (a.index) return a;
        for (const Index& ix : t.indexes) {
            if (ix.spatial) continue;
            const auto it = range.find(ix.cols[0]);
            if (it == range.end()) continue;
            a.index = &ix;
            a.low = it->second.low; a.high = it->second.high;
            a.low_open = it->second.low_open; a.high_open = it->second.high_open;
            return a;
        }
        if (src > 0 && !eq.empty()) { a.hash_col = eq.begin()->first; a.hash_value = eq.begin()->second; }
        return a;
    }

    // Row numbers to look at, ascending; nullopt means all of them.
    static std::optional<std::vector<size_t>> candidates(const Table& t, Level& lv, const Env& env) {
        const Access& a = lv.access;
        std::vector<size_t> out;
        const auto fits = [&](const CellValue& v, int col) {   // the same complaint a full scan would raise
            for (const Row& r : t.rows)
                if (!is_null(r[size_t(col)])) { compare_checked(r[size_t(col)], v); break; }
        };
        if (a.hash_col >= 0) {
            const CellValue v = eval(*a.hash_value, env);
            if (is_null(v)) return out;
            if (!lv.is_built) {
                for (size_t i = 0; i < t.rows.size(); ++i)
                    if (!is_null(t.rows[i][size_t(a.hash_col)])) lv.built.emplace(Row{t.rows[i][size_t(a.hash_col)]}, i);
                lv.is_built = true;
            }
            if (!lv.built.empty()) compare_checked(lv.built.begin()->first[0], v);
            const auto [b, e] = lv.built.equal_range(Row{v});
            for (auto it = b; it != e; ++it) out.push_back(it->second);
            return out;   // equal keys keep insertion order, which is row order
        }
        if (!a.index) return std::nullopt;
        if (a.index->spatial) {
            BBox3D q;
            if (a.box) {
                const CellValue v = eval(*a.box, env);
                if (is_null(v)) return out;
                q = as_box(v, "BBOX_INTERSECTS");
            } else {
                std::vector<CellValue> v;
                for (const auto& x : a.box_args) v.push_back(eval(*x, env));
                if (std::any_of(v.begin(), v.end(), is_null)) return out;
                q = make_box(v, 0);
            }
            const BoxTree& tree = t.box_tree(*a.index);
            tree.query(q, out);
            for (size_t i = tree.covered(); i < t.rows.size(); ++i) out.push_back(i);
        } else if (!a.equal.empty()) {
            Row key;
            for (size_t i = 0; i < a.equal.size(); ++i) {
                key.push_back(eval(*a.equal[i], env));
                if (is_null(key.back())) return out;
                fits(key.back(), a.index->cols[i]);
            }
            for (auto it = a.index->entries.lower_bound(key); it != a.index->entries.end(); ++it) {
                bool same = true;
                for (size_t i = 0; same && i < key.size(); ++i) same = compare_values(it->first[i], key[i]) == 0;
                if (!same) break;
                out.push_back(it->second);
            }
        } else {
            CellValue lo, hi;
            if (a.low) { lo = eval(*a.low, env); if (is_null(lo)) return out; fits(lo, a.index->cols[0]); }
            if (a.high) { hi = eval(*a.high, env); if (is_null(hi)) return out; fits(hi, a.index->cols[0]); }
            auto it = a.low ? a.index->entries.lower_bound(Row{lo}) : a.index->entries.begin();
            for (; it != a.index->entries.end(); ++it) {
                const CellValue& k = it->first[0];
                if (is_null(k) || (a.low && a.low_open && compare_values(k, lo) == 0)) continue;
                if (a.high) {
                    const int c = compare_values(k, hi);
                    if (c > 0 || (c == 0 && a.high_open)) break;
                }
                out.push_back(it->second);
            }
        }
        std::sort(out.begin(), out.end());
        return out;
    }

    static bool passes(const std::vector<ExprPtr>& conds, const Env& env) {
        return std::all_of(conds.begin(), conds.end(), [&](const auto& c) { return truth(eval(*c, env)) == 1; });
    }

    // Calls visit(tuple) for every joined row that satisfies the conditions; stops when it returns false.
    template <typename Visit>
    void scan(const std::vector<Source>& src, const ExprPtr& where, Visit visit) {
        std::vector<Level> levels(src.size());
        std::vector<ExprPtr> conds, fixed;
        split_and(where, conds);
        for (const auto& c : conds) {
            const int at = last_source(*c);
            if (at < 0) { fixed.push_back(c); continue; }
            Level& lv = levels[size_t(at)];
            (src[size_t(at)].join == FromItem::Join::Left ? lv.filter : lv.match).push_back(c);
        }
        for (size_t s = 0; s < src.size(); ++s) {
            std::vector<ExprPtr> on;
            split_and(src[s].on, on);
            levels[s].match.insert(levels[s].match.begin(), on.begin(), on.end());
            levels[s].access = choose_access(*src[s].table, int(s), levels[s].match);
        }
        Tuple tuple(src.size(), nullptr);
        const Env env{&tuple, nullptr};
        if (!passes(fixed, env)) return;

        const std::function<bool(size_t)> step = [&](size_t s) -> bool {
            if (s == src.size()) return visit(tuple);
            Level& lv = levels[s];
            const Table& t = *src[s].table;
            bool matched = false;
            const auto try_row = [&](size_t i) {
                ++examined_;
                tuple[s] = &t.rows[i];
                if (!passes(lv.match, env)) return true;
                matched = true;
                return !passes(lv.filter, env) || step(s + 1);
            };
            if (const auto some = candidates(t, lv, env)) {
                for (size_t i : *some) if (!try_row(i)) return false;
            } else {
                for (size_t i = 0; i < t.rows.size(); ++i) if (!try_row(i)) return false;
            }
            if (!matched && src[s].join == FromItem::Join::Left) {
                tuple[s] = nullptr;
                if (passes(lv.filter, env) && !step(s + 1)) return false;
            }
            return true;
        };
        step(0);
    }

    // ---------------- SELECT ----------------

    Source open_source(const FromItem& f) {
        Source s;
        s.alias = f.alias;
        s.join = f.join;
        s.on = f.on;
        if (f.sub) {
            QueryResult r = select(*f.sub);
            auto t = std::make_shared<Table>();
            for (auto& h : r.headers) t->columns.push_back({h, ColType::Text, false, false, {}});
            t->rows = std::move(r.rows);
            s.table = std::move(t);
            return s;
        }
        const std::string key = to_lower(f.table);
        if (!f.is_call) {
            const auto it = tables_.find(key);
            if (it != tables_.end()) { s.table = it->second; return s; }
        }
        std::vector<CellValue> args;
        for (const auto& a : f.call_args) args.push_back(constant(*a));
        if (source_ && reserved_.count(key)) s.table = source_(key, args);
        if (!s.table) throw SqlError((f.is_call ? "Unknown table function: " : "Unknown table: ") + f.table);
        outside_ = true;
        return s;
    }

    struct Accumulator {
        int64_t count = 0, isum = 0;
        double dsum = 0.0, lost = 0.0;            // lost: rounding error of dsum (Neumaier)
        bool real = false;
        CellValue extreme;
        std::set<Row, RowLess> seen;

        void add(const Expr& e, const Env& env) {
            CellValue v = e.star ? CellValue{int64_t(1)} : eval(*e.args[0], env);
            if (is_null(v)) return;
            if (e.distinct && !seen.insert(Row{v}).second) return;
            ++count;
            if (e.name == "SUM" || e.name == "AVG") {
                const double x = as_double(v, e.name.c_str());
                const double t = dsum + x;
                if (std::isfinite(t)) lost += std::fabs(dsum) >= std::fabs(x) ? (dsum - t) + x : (x - t) + dsum;
                dsum = t;
                if (const auto* i = std::get_if<int64_t>(&v)) { if (!real && e.name == "SUM") isum = checked_add(isum, *i); }
                else real = true;
            } else if (e.name != "COUNT") {
                if (is_null(extreme)) { extreme = std::move(v); return; }
                const int c = compare_checked(v, extreme);
                if (e.name == "MIN" ? c < 0 : c > 0) extreme = std::move(v);
            }
        }
        CellValue result(const Expr& e) const {
            if (e.name == "COUNT") return count;
            if (count == 0) return {};
            if (e.name == "SUM") return real ? finite(dsum + lost) : CellValue{isum};
            if (e.name == "AVG") return finite((dsum + lost) / double(count));
            return extreme;
        }
    };

    std::optional<size_t> row_count(const ExprPtr& e, const char* what) {
        if (!e) return std::nullopt;
        const CellValue v = constant(*e);
        const auto* n = std::get_if<int64_t>(&v);
        if (!n || *n < 0) throw SqlError(std::string(what) + " needs a whole number, zero or more");
        return static_cast<size_t>(*n);
    }

    QueryResult select(SelectStmt& q) {
        std::vector<Source> src;
        for (const FromItem& f : q.from) {
            src.push_back(open_source(f));
            for (size_t i = 0; i + 1 < src.size(); ++i)
                if (same_name(src[i].alias, src.back().alias)) throw SqlError("Table name used twice, add an alias: " + f.alias);
            if (src.back().on) bind(*src.back().on, Scope{&src, src.size(), nullptr});
        }
        const Scope plain{&src, src.size(), nullptr};
        if (q.where) bind(*q.where, plain);
        const auto limit = row_count(q.limit, "LIMIT");
        const size_t offset = row_count(q.offset, "OFFSET").value_or(0);

        // Output columns.
        QueryResult res;
        std::vector<ExprPtr> outs;
        std::vector<std::string> names;           // what ORDER BY and GROUP BY may call them
        std::vector<Expr*> aggs;
        const Scope grouped{&src, src.size(), &aggs};
        for (const SelectItem& it : q.items) {
            if (it.star) {
                bool any = false;
                for (size_t s = 0; s < src.size(); ++s) {
                    if (!it.star_table.empty() && !same_name(src[s].alias, it.star_table)) continue;
                    any = true;
                    for (size_t c = 0; c < src[s].table->columns.size(); ++c) {
                        auto e = std::make_shared<Expr>();
                        e->kind = Expr::Kind::Column;
                        e->name = src[s].table->columns[c].name;
                        e->src = int(s);
                        e->col = int(c);
                        res.headers.push_back(e->name);
                        names.push_back(e->name);
                        outs.push_back(std::move(e));
                    }
                }
                if (!any) throw SqlError(it.star_table.empty() ? "SELECT * needs a FROM clause" : "Unknown table: " + it.star_table);
                continue;
            }
            bind(*it.expr, grouped);
            const std::string own = it.expr->kind == Expr::Kind::Column ? it.expr->name : it.text;
            res.headers.push_back(it.alias.empty() ? own : it.alias);
            names.push_back(it.alias);
            outs.push_back(it.expr);
        }

        // An ORDER BY or GROUP BY entry may be an output column's number or name.
        const auto output_ref = [&](const Expr& e) -> int {
            if (e.kind == Expr::Kind::Literal && std::holds_alternative<int64_t>(e.value)) {
                const int64_t n = std::get<int64_t>(e.value);
                if (n < 1 || n > int64_t(outs.size())) throw SqlError("There is no output column " + std::to_string(n));
                return int(n - 1);
            }
            if (e.kind == Expr::Kind::Column && e.table.empty())
                for (size_t i = 0; i < names.size(); ++i)
                    if (!names[i].empty() && same_name(names[i], e.name)) return int(i);
            return -1;
        };
        std::vector<ExprPtr> groups;
        for (const auto& g : q.group_by) {
            bool is_column = false;
            if (g->kind == Expr::Kind::Column && g->table.empty())
                for (const Source& s : src) is_column = is_column || s.table->column_index(g->name) >= 0;
            const int o = is_column ? -1 : output_ref(*g);
            if (o >= 0) {
                if (!aggs.empty() && contains_aggregate(*outs[size_t(o)])) throw SqlError("GROUP BY cannot name an aggregate");
                groups.push_back(outs[size_t(o)]);
            } else {
                bind(*g, plain);
                groups.push_back(g);
            }
        }
        if (q.having) bind(*q.having, grouped);
        struct Key { int out; ExprPtr expr; bool desc; };
        std::vector<Key> keys;
        for (const OrderItem& o : q.order_by) {
            int out = output_ref(*o.expr);
            if (out < 0) {
                bind(*o.expr, grouped);
                for (size_t i = 0; i < outs.size() && out < 0; ++i) if (same_expr(*o.expr, *outs[i])) out = int(i);
                if (out < 0 && q.distinct) throw SqlError("With SELECT DISTINCT, ORDER BY must use an output column");
            }
            keys.push_back({out, o.expr, o.desc});
        }

        // Rows, or one result per group.
        struct Result { Row out, order; };
        std::vector<Result> results;
        const size_t enough = limit && keys.empty() && !q.distinct ? (*limit > SIZE_MAX - offset ? SIZE_MAX : *limit + offset) : SIZE_MAX;
        const auto emit = [&](const Env& env) {
            Result r;
            r.out.reserve(outs.size());
            for (const auto& e : outs) r.out.push_back(eval(*e, env));
            for (const Key& k : keys) if (k.out < 0) r.order.push_back(eval(*k.expr, env));
            results.push_back(std::move(r));
            return results.size() < enough;
        };

        if (aggs.empty() && groups.empty() && !q.having) {
            if (enough > 0) scan(src, q.where, [&](const Tuple& t) { return emit(Env{&t, nullptr}); });
        } else {
            for (const auto& e : outs) check_grouped(*e, groups);
            if (q.having) check_grouped(*q.having, groups);
            for (const Key& k : keys) if (k.out < 0) check_grouped(*k.expr, groups);
            struct Group { Tuple first; std::vector<Accumulator> acc; };
            std::vector<Group> all;
            std::map<Row, size_t, RowLess> by_key;
            scan(src, q.where, [&](const Tuple& t) {
                const Env env{&t, nullptr};
                Row key;
                for (const auto& g : groups) key.push_back(eval(*g, env));
                const auto [it, fresh] = by_key.try_emplace(std::move(key), all.size());
                if (fresh) all.push_back({t, std::vector<Accumulator>(aggs.size())});
                for (size_t a = 0; a < aggs.size(); ++a) all[it->second].acc[a].add(*aggs[a], env);
                return true;
            });
            if (all.empty() && groups.empty()) all.push_back({Tuple(src.size(), nullptr), std::vector<Accumulator>(aggs.size())});
            for (const Group& g : all) {
                std::vector<CellValue> values;
                for (size_t a = 0; a < aggs.size(); ++a) values.push_back(g.acc[a].result(*aggs[a]));
                const Env env{&g.first, &values};
                if (q.having && truth(eval(*q.having, env)) != 1) continue;
                if (!emit(env)) break;
            }
        }

        if (q.distinct) {
            std::set<Row, RowLess> seen;
            std::vector<Result> kept;
            for (Result& r : results) if (seen.insert(r.out).second) kept.push_back(std::move(r));
            results = std::move(kept);
        }
        if (!keys.empty()) {
            std::stable_sort(results.begin(), results.end(), [&](const Result& a, const Result& b) {
                size_t extra = 0;
                for (const Key& k : keys) {
                    const bool own = k.out < 0;
                    const CellValue& x = own ? a.order[extra] : a.out[size_t(k.out)];
                    const CellValue& y = own ? b.order[extra] : b.out[size_t(k.out)];
                    if (own) ++extra;
                    if (const int c = compare_values(x, y)) return k.desc ? c > 0 : c < 0;
                }
                return false;
            });
        }
        const size_t begin = std::min(offset, results.size());
        const size_t end = limit ? begin + std::min(*limit, results.size() - begin) : results.size();
        res.rows.reserve(end - begin);
        for (size_t i = begin; i < end; ++i) res.rows.push_back(std::move(results[i].out));
        res.status_message = count_rows("SELECTED", res.rows.size());
        return res;
    }

    static bool contains_aggregate(const Expr& e) {
        return e.agg >= 0 || std::any_of(e.args.begin(), e.args.end(), [](const auto& a) { return contains_aggregate(*a); });
    }

    // ---------------- changes ----------------

    ColumnDef define_column(const ColumnSpec& c) {
        ColumnDef d{c.name, c.type, c.not_null || c.primary_key, c.autoincrement, {}};
        if (c.default_value) d.default_value = coerce(constant(*c.default_value), c.type, c.name);
        if (c.autoincrement && (c.type != ColType::Int64 || !c.primary_key))
            throw SqlError("AUTOINCREMENT needs an INT64 PRIMARY KEY column: " + c.name);
        return d;
    }

    static void add_key(Table& t, const std::vector<std::string>& cols, bool primary) {
        Index ix;
        ix.unique = true;
        ix.primary = primary;
        for (const auto& c : cols) {
            const int i = need_column(t, c);
            if (t.columns[size_t(i)].type == ColType::BBox3D) throw SqlError("A BBOX column cannot be a key: " + c);
            if (std::count(ix.cols.begin(), ix.cols.end(), i)) throw SqlError("Column named twice in a key: " + c);
            if (primary) t.columns[size_t(i)].not_null = true;
            ix.cols.push_back(i);
        }
        t.add_index(std::move(ix));
    }

    QueryResult create_table(const Statement& st) {
        if (st.if_exists && tables_.count(to_lower(st.table))) return done("TABLE " + st.table + " ALREADY EXISTS");
        check_new_name(st.table);
        auto t = std::make_shared<Table>();
        t->name = st.table;
        if (st.columns.empty()) throw SqlError("A table needs at least one column");
        std::vector<std::string> primary = st.table_keys.at(0);
        for (const ColumnSpec& c : st.columns) {
            if (t->column_index(c.name) >= 0) throw SqlError("Column defined twice: " + c.name);
            t->columns.push_back(define_column(c));
            if (c.primary_key) {
                if (!primary.empty()) throw SqlError("A table has one PRIMARY KEY; use PRIMARY KEY (a, b) for several columns");
                primary = {c.name};
            }
        }
        if (!primary.empty()) add_key(*t, primary, true);
        for (const ColumnSpec& c : st.columns) if (c.unique) add_key(*t, {c.name}, false);
        for (size_t i = 1; i < st.table_keys.size(); ++i) add_key(*t, st.table_keys[i], false);
        tables_[to_lower(st.table)] = std::move(t);
        return done("CREATED TABLE " + st.table);
    }

    // Fills in defaults and automatic numbers, checks types and NOT NULL.
    static Row finish_row(const Table& t, Row values, const std::vector<char>& given, int64_t& next_auto) {
        for (size_t c = 0; c < t.columns.size(); ++c) {
            const ColumnDef& d = t.columns[c];
            CellValue& v = values[c];
            if (!given[c]) v = d.default_value;
            v = coerce(std::move(v), d.type, d.name);
            if (d.autoincrement) {
                if (is_null(v)) {
                    if (next_auto == INT64_MAX) throw SqlError("AUTOINCREMENT ran out of numbers");
                    v = next_auto;
                }
                next_auto = std::max(next_auto, std::min(std::get<int64_t>(v), INT64_MAX - 1) + 1);
            }
            if (d.not_null && is_null(v)) throw SqlError("Column " + d.name + " cannot be NULL");
        }
        return values;
    }

    QueryResult insert(const Statement& st) {
        std::vector<Row> source;
        if (st.select) source = select(*st.select).rows;
        const Table& now = *lookup_for_change(st.table);
        std::vector<size_t> where;
        std::vector<char> given(now.columns.size(), st.column_names.empty());
        if (st.column_names.empty()) {
            for (size_t c = 0; c < now.columns.size(); ++c) where.push_back(c);
        } else {
            for (const auto& n : st.column_names) {
                const auto c = size_t(need_column(now, n));
                if (given[c]) throw SqlError("Column named twice: " + n);
                given[c] = 1;
                where.push_back(c);
            }
        }
        if (!st.select)
            for (const auto& exprs : st.rows) {
                Row r;
                for (const auto& e : exprs) r.push_back(constant(*e));
                source.push_back(std::move(r));
            }
        std::vector<Row> added;
        added.reserve(source.size());
        int64_t next_auto = now.next_auto;
        for (Row& s : source) {
            if (s.size() != where.size())
                throw SqlError("Column count mismatch: " + std::to_string(s.size()) + " values for " + std::to_string(where.size()) + " columns");
            Row r(now.columns.size());
            for (size_t i = 0; i < s.size(); ++i) r[where[i]] = std::move(s[i]);
            added.push_back(finish_row(now, std::move(r), given, next_auto));
        }
        const size_t n = added.size();
        Table& t = writable(st.table);
        t.append(std::move(added));
        t.next_auto = next_auto;
        return done(count_rows("INSERTED", n, " INTO " + t.name));
    }

    std::shared_ptr<const Table> lookup_for_change(const std::string& name) const {
        if (!tables_.count(to_lower(name)) && reserved_.count(to_lower(name))) throw SqlError(name + " cannot be changed this way");
        return lookup(name);
    }

    // Row numbers that satisfy WHERE, ascending.
    std::vector<size_t> matching(const std::shared_ptr<const Table>& t, const ExprPtr& where, std::vector<Source>& src) {
        src = {Source{t->name, t, FromItem::Join::First, nullptr}};
        if (where) bind(*where, Scope{&src, 1, nullptr});
        std::vector<size_t> at;
        scan(src, where, [&](const Tuple& r) { at.push_back(size_t(r[0] - t->rows.data())); return true; });
        return at;
    }

    QueryResult update(const Statement& st) {
        std::shared_ptr<const Table> now = lookup_for_change(st.table);
        std::vector<Source> src;
        std::vector<size_t> at = matching(now, st.where, src);
        std::vector<std::pair<size_t, ExprPtr>> sets;
        for (const auto& [name, e] : st.sets) {
            const auto c = size_t(need_column(*now, name));
            for (const auto& s : sets) if (s.first == c) throw SqlError("Column set twice: " + name);
            bind(*e, Scope{&src, 1, nullptr});
            sets.emplace_back(c, e);
        }
        std::vector<Row> changed;
        changed.reserve(at.size());
        int64_t next_auto = now->next_auto;
        for (size_t i : at) {
            const Tuple tuple{&now->rows[i]};
            Row r = now->rows[i];
            for (const auto& [c, e] : sets) {
                const ColumnDef& d = now->columns[c];
                r[c] = coerce(eval(*e, Env{&tuple, nullptr}), d.type, d.name);
                if (d.not_null && is_null(r[c])) throw SqlError("Column " + d.name + " cannot be NULL");
                if (d.autoincrement) next_auto = std::max(next_auto, std::min(std::get<int64_t>(r[c]), INT64_MAX - 1) + 1);
            }
            changed.push_back(std::move(r));
        }
        src.clear();
        now.reset();                              // so that writable() need not copy the table
        Table& t = writable(st.table);
        t.replace(at, std::move(changed));
        t.next_auto = next_auto;
        return done(count_rows("UPDATED", at.size(), " IN " + t.name));
    }

    QueryResult erase(const Statement& st) {
        std::shared_ptr<const Table> now = lookup_for_change(st.table);
        std::vector<Source> src;
        const std::vector<size_t> at = matching(now, st.where, src);
        src.clear();
        now.reset();
        Table& t = writable(st.table);
        t.erase(at);
        return done(count_rows("DELETED", at.size(), " FROM " + t.name));
    }

    // Index names are unique across the database.
    std::pair<std::string, size_t> find_index(const std::string& name) const {
        for (const auto& [key, t] : tables_)
            for (size_t i = 0; i < t->indexes.size(); ++i)
                if (!t->indexes[i].name.empty() && same_name(t->indexes[i].name, name)) return {key, i};
        return {};
    }

    QueryResult create_index(const Statement& st) {
        if (!find_index(st.name).first.empty()) {
            if (st.if_exists) return done("INDEX " + st.name + " ALREADY EXISTS");
            throw SqlError("Index already exists: " + st.name);
        }
        const Table& now = *lookup_for_change(st.table);
        Index ix;
        ix.name = st.name;
        ix.unique = st.unique;
        for (const auto& c : st.column_names) {
            const int i = need_column(now, c);
            if (std::count(ix.cols.begin(), ix.cols.end(), i)) throw SqlError("Column named twice in an index: " + c);
            if (now.columns[size_t(i)].type == ColType::BBox3D && (st.unique || st.column_names.size() > 1))
                throw SqlError("An index on a BBOX column has that one column and is not UNIQUE");
            ix.cols.push_back(i);
        }
        writable(st.table).add_index(std::move(ix));
        return done("CREATED INDEX " + st.name);
    }

    QueryResult alter(const Statement& st) {
        using K = Statement::Kind;
        std::shared_ptr<const Table> held = lookup_for_change(st.table);
        const std::string name = held->name;
        if (st.kind == K::AlterAdd) {
            const ColumnSpec& c = st.columns.at(0);
            if (held->column_index(c.name) >= 0) throw SqlError("Column already exists: " + c.name);
            if (c.primary_key || c.unique) throw SqlError("Add the column first, then CREATE UNIQUE INDEX on it");
            ColumnDef d = define_column(c);
            if (d.not_null && is_null(d.default_value) && !held->rows.empty())
                throw SqlError("A NOT NULL column added to a table with rows needs a DEFAULT");
            change(st.table, held).add_column(std::move(d));
        } else if (st.kind == K::AlterDrop) {
            const auto c = size_t(need_column(*held, st.name));
            if (held->columns.size() == 1) throw SqlError("Cannot drop the only column");
            change(st.table, held).drop_column(c);
        } else if (st.kind == K::AlterRenameColumn) {
            const int c = need_column(*held, st.column_names[0]), other = held->column_index(st.column_names[1]);
            if (other >= 0 && other != c) throw SqlError("Column already exists: " + st.column_names[1]);
            change(st.table, held).columns[size_t(c)].name = st.column_names[1];
        } else {
            if (!same_name(st.table, st.name)) check_new_name(st.name);
            change(st.table, held).name = st.name;
            auto node = tables_.extract(to_lower(st.table));
            node.key() = to_lower(st.name);
            tables_.insert(std::move(node));
        }
        return done("ALTERED TABLE " + name);
    }
    // Lets go of the reading handle first, so that writable() need not copy the table.
    Table& change(const std::string& name, std::shared_ptr<const Table>& held) {
        held.reset();
        return writable(name);
    }

    // ---------------- CSV ----------------

    void need_files() {
        if (!files_) throw SqlError("File access is switched off");
        outside_ = true;
    }

    struct CsvField { std::string text; bool quoted = false; };

    // Reads one record; quoted fields may contain commas, doubled quotes and line breaks.
    static bool read_csv(std::istream& in, std::vector<CsvField>& out) {
        out.clear();
        if (in.peek() == std::char_traits<char>::eof()) return false;
        CsvField f;
        bool quoted = false;
        for (int ch = in.get();; ch = in.get()) {
            if (ch == std::char_traits<char>::eof()) {
                if (quoted) throw SqlError("CSV file ends inside a quoted field");
                break;
            }
            const char c = static_cast<char>(ch);
            if (quoted) {
                if (c != '"') f.text.push_back(c);
                else if (in.peek() == '"') f.text.push_back(static_cast<char>(in.get()));
                else quoted = false;
            } else if (c == '"' && f.text.empty() && !f.quoted) {
                quoted = f.quoted = true;
            } else if (c == ',') {
                out.push_back(std::move(f));
                f = {};
            } else if (c == '\n') {
                break;
            } else if (c != '\r' || in.peek() != '\n') {
                f.text.push_back(c);
            }
        }
        out.push_back(std::move(f));
        return true;
    }

    // An unquoted empty field is NULL; BBOX columns take "BBOX(...)" text.
    QueryResult copy_from(const Statement& st) {
        need_files();
        const Table& now = *lookup_for_change(st.table);
        std::ifstream in(st.path, std::ios::binary);
        if (!in) throw SqlError("Cannot read file: " + st.path);
        std::vector<CsvField> f;
        std::vector<size_t> where;
        for (size_t c = 0; c < now.columns.size(); ++c) where.push_back(c);
        std::vector<char> given(now.columns.size(), 1);
        if (st.header) {
            if (!read_csv(in, f)) throw SqlError("CSV file is empty: " + st.path);
            if (!f.empty() && f[0].text.substr(0, 3) == "\xEF\xBB\xBF") f[0].text.erase(0, 3);
            where.clear();
            given.assign(now.columns.size(), 0);
            for (const auto& h : f) {
                const auto c = size_t(need_column(now, h.text));
                if (given[c]) throw SqlError("Column named twice in the CSV header: " + h.text);
                given[c] = 1;
                where.push_back(c);
            }
        }
        std::vector<Row> added;
        int64_t next_auto = now.next_auto;
        for (size_t record = st.header ? 2 : 1; read_csv(in, f); ++record) {
            if (f.size() == 1 && f[0].text.empty() && !f[0].quoted && where.size() != 1) continue;   // blank line
            try {
                if (f.size() != where.size())
                    throw SqlError(std::to_string(f.size()) + " fields for " + std::to_string(where.size()) + " columns");
                Row r(now.columns.size());
                for (size_t i = 0; i < f.size(); ++i) {
                    const ColType type = now.columns[where[i]].type;
                    if (f[i].text.empty() && !f[i].quoted) continue;
                    if (type == ColType::Text) r[where[i]] = std::move(f[i].text);
                    else if (type != ColType::BBox3D) r[where[i]] = parse_number(f[i].text, type);
                    else {
                        const auto stm = Parser::parse("SELECT " + f[i].text);
                        if (stm.size() != 1 || stm[0].select->items.size() != 1 || !stm[0].select->from.empty() || !stm[0].select->items[0].expr)
                            throw SqlError("Not a BBOX: " + f[i].text);
                        r[where[i]] = constant(*stm[0].select->items[0].expr);
                    }
                }
                added.push_back(finish_row(now, std::move(r), given, next_auto));
            } catch (const std::exception& e) {
                throw SqlError("CSV record " + std::to_string(record) + ": " + e.what());
            }
        }
        if (in.bad()) throw SqlError("Cannot read file: " + st.path);
        const size_t n = added.size();
        Table& t = writable(st.table);
        t.append(std::move(added));
        t.next_auto = next_auto;
        return done(count_rows("COPIED", n, " INTO " + t.name));
    }

    QueryResult copy_to(const Statement& st) {
        need_files();
        QueryResult r;
        if (st.select) r = select(*st.select);
        else {
            const auto q = Parser::parse("SELECT * FROM \"" + quoted(st.table) + "\"");
            r = select(*q[0].select);
        }
        std::ofstream out(st.path, std::ios::binary | std::ios::trunc);
        if (!out) throw SqlError("Cannot write file: " + st.path);
        out << csv_text(r, st.header);
        out.close();
        if (!out) throw SqlError("Cannot write file: " + st.path);
        return done(count_rows("COPIED", r.rows.size(), " TO " + st.path));
    }
    static std::string quoted(const std::string& s) {
        std::string q;
        for (char c : s) q += c == '"' ? "\"\"" : std::string(1, c);
        return q;
    }

public:
    // CSV as COPY writes it: NULL is empty, empty text is "".
    static std::string csv_text(const QueryResult& r, bool header) {
        const auto field = [](const std::string& s, bool text) {
            if (!(text && s.empty()) && s.find_first_of(",\"\r\n") == std::string::npos) return s;
            return "\"" + quoted(s) + "\"";
        };
        std::string out;
        if (header) {
            for (size_t i = 0; i < r.headers.size(); ++i) out += (i ? "," : "") + field(r.headers[i], true);
            out += '\n';
        }
        for (const Row& row : r.rows) {
            for (size_t i = 0; i < row.size(); ++i) {
                if (i) out += ',';
                if (!is_null(row[i])) out += field(value_text(row[i]), std::holds_alternative<std::string>(row[i]));
            }
            out += '\n';
        }
        return out;
    }

private:
    // ---------------- dispatch ----------------

    QueryResult show_tables() const {
        QueryResult r;
        r.headers = {"table", "rows", "columns"};
        for (const auto& [key, t] : tables_)
            r.rows.push_back({t->name, int64_t(t->rows.size()), int64_t(t->columns.size())});
        r.status_message = std::to_string(tables_.size()) + (tables_.size() == 1 ? " TABLE" : " TABLES");
        return r;
    }

    QueryResult describe(const std::string& name) const {
        std::shared_ptr<const Table> t;
        if (tables_.count(to_lower(name)) || !source_ || !reserved_.count(to_lower(name))) t = lookup(name);
        else t = source_(to_lower(name), {});
        QueryResult r;
        r.headers = {"column", "type", "constraints", "default"};
        for (size_t c = 0; c < t->columns.size(); ++c) {
            const ColumnDef& d = t->columns[c];
            std::string s = d.not_null ? "NOT NULL" : "";
            const auto add = [&s](const std::string& w) { s += (s.empty() ? "" : ", ") + w; };
            if (d.autoincrement) add("AUTOINCREMENT");
            for (const Index& ix : t->indexes) {
                if (!std::count(ix.cols.begin(), ix.cols.end(), int(c))) continue;
                add(ix.primary ? "PRIMARY KEY" : ix.name.empty() ? "UNIQUE" : (ix.unique ? "UNIQUE INDEX " : "INDEX ") + ix.name);
            }
            r.rows.push_back({d.name, std::string(type_name(d.type)), s, is_null(d.default_value) ? CellValue{} : CellValue{value_text(d.default_value)}});
        }
        r.status_message = std::to_string(t->columns.size()) + (t->columns.size() == 1 ? " COLUMN" : " COLUMNS");
        return r;
    }

    QueryResult run(const Statement& st) {
        using K = Statement::Kind;
        outside_ = false;
        switch (st.kind) {
            case K::Select: return select(*st.select);
            case K::Insert: return insert(st);
            case K::Update: return update(st);
            case K::Delete: return erase(st);
            case K::CreateTable: return create_table(st);
            case K::DropTable:
                if (st.if_exists && !tables_.count(to_lower(st.table))) return done("NO TABLE " + st.table);
                lookup_for_change(st.table);
                tables_.erase(to_lower(st.table));
                return done("DROPPED TABLE " + st.table);
            case K::CreateIndex: return create_index(st);
            case K::DropIndex: {
                const auto [key, i] = find_index(st.name);
                if (key.empty()) {
                    if (st.if_exists) return done("NO INDEX " + st.name);
                    throw SqlError("Unknown index: " + st.name);
                }
                Table& t = writable(key);
                t.indexes.erase(t.indexes.begin() + std::ptrdiff_t(i));
                return done("DROPPED INDEX " + st.name);
            }
            case K::AlterAdd: case K::AlterDrop: case K::AlterRename: case K::AlterRenameColumn: return alter(st);
            case K::Begin:
                if (snapshot_) throw SqlError("A transaction is already open");
                snapshot_ = tables_;
                return done("BEGIN");
            case K::Commit:
                if (!snapshot_) throw SqlError("No transaction is open");
                snapshot_.reset();
                return done("COMMIT");
            case K::Rollback:
                if (!snapshot_) throw SqlError("No transaction is open");
                tables_ = std::move(*snapshot_);
                snapshot_.reset();
                return done("ROLLBACK");
            case K::ShowTables: return show_tables();
            case K::Describe: return describe(st.table);
            case K::CopyFrom: return copy_from(st);
            case K::CopyTo: return copy_to(st);
            case K::Checkpoint: case K::Import: case K::Export: case K::DropMedia: case K::SetStorage:
                throw SqlError("This statement needs a database file");
        }
        throw SqlError("Unsupported SQL statement");
    }
};

} // namespace briansdb::sql
