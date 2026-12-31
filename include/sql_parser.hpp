#pragma once
// SQL text -> statements. A hand-written lexer and recursive-descent parser;
// docs/SQL.md lists the accepted language.

#include "sql_value.hpp"
#include <algorithm>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace briansdb::sql {

struct SqlError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// ---------------- syntax tree ----------------

struct SelectStmt;
struct Expr;
using ExprPtr = std::shared_ptr<Expr>;

struct Expr {
    enum class Kind { Literal, Column, Unary, Binary, Func, IsNull, In, Between, Like, Case, Cast, Subquery, Exists };
    Kind kind = Kind::Literal;
    CellValue value;                      // Literal; result of an evaluated Subquery / Exists
    std::string table, name;              // Column (qualifier, name); Func name in upper case
    std::string op;                       // Unary: - NOT; Binary: + - * / % || = != < <= > >= AND OR
    std::vector<ExprPtr> args;            // operands; Case: [when, then]..., else last if has_else
    bool negated = false;                 // NOT IN, NOT LIKE, NOT BETWEEN, IS NOT NULL
    bool star = false, distinct = false;  // COUNT(*), COUNT(DISTINCT x)
    bool has_else = false, has_operand = false;   // Case
    ColType cast_to = ColType::Text;
    std::shared_ptr<SelectStmt> sub;      // Subquery, Exists, In (SELECT ...)
    int depth = 1;
    // Filled in by the engine:
    int src = -1, col = -1;               // Column: source and column number
    int agg = -1;                         // aggregate slot
    bool in_ready = false, in_has_null = false;
    int in_class = 0;                     // class of the listed values (sql_value.hpp)
    std::shared_ptr<std::set<Row, RowLess>> in_set;
};

struct FromItem {
    enum class Join { First, Inner, Left };
    Join join = Join::First;
    std::string table, alias;
    bool is_call = false;                 // table function: SIMILAR(3, 10)
    std::vector<ExprPtr> call_args;
    std::shared_ptr<SelectStmt> sub;      // (SELECT ...) alias
    ExprPtr on;
};

struct SelectItem {
    bool star = false;
    std::string star_table;               // t.*
    ExprPtr expr;
    std::string alias, text;
};

struct OrderItem { ExprPtr expr; bool desc = false; };

struct SelectStmt {
    bool distinct = false;
    std::vector<SelectItem> items;
    std::vector<FromItem> from;
    ExprPtr where, having, limit, offset;
    std::vector<ExprPtr> group_by;
    std::vector<OrderItem> order_by;
};

struct ColumnSpec {
    std::string name;
    ColType type = ColType::Text;
    bool not_null = false, primary_key = false, unique = false, autoincrement = false;
    ExprPtr default_value;
};

struct Statement {
    enum class Kind {
        CreateTable, DropTable, AlterAdd, AlterDrop, AlterRename, AlterRenameColumn, CreateIndex, DropIndex,
        Insert, Update, Delete, Select, Begin, Commit, Rollback, ShowTables, Describe,
        CopyFrom, CopyTo, Checkpoint, Import, Export, DropMedia, SetStorage
    };
    Kind kind = Kind::Select;
    std::string text;                     // the statement as written, without the ';'
    std::string table, name, path;        // name: index, column or label
    bool if_exists = false, unique = false, header = false;
    std::vector<ColumnSpec> columns;
    std::vector<std::vector<std::string>> table_keys;   // [0] PRIMARY KEY (..), then UNIQUE (..)
    std::vector<std::string> column_names;
    std::vector<std::vector<ExprPtr>> rows;             // INSERT ... VALUES
    std::vector<std::pair<std::string, ExprPtr>> sets;  // UPDATE ... SET
    ExprPtr where;
    std::shared_ptr<SelectStmt> select;                 // SELECT; INSERT ... SELECT; COPY (SELECT ...) TO
    std::string word;                                   // IMPORT kind, storage mode
    std::vector<uint32_t> numbers;                      // IMPORT SIZE, EXPORT CLIP
    uint64_t id = 0;                                    // media id
};

// ---------------- lexer ----------------

struct Token {
    enum class Kind { Ident, QuotedIdent, Number, String, Op, End };
    Kind kind = Kind::End;
    std::string text;       // Ident as written, String unescaped
    std::string upper;      // Ident in upper case
    size_t begin = 0, end = 0;
};

inline std::vector<Token> tokenize(std::string_view s) {
    std::vector<Token> out;
    size_t i = 0;
    const auto is_id = [](unsigned char c) { return std::isalnum(c) || c == '_' || c >= 0x80; };
    while (true) {
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        if (s.substr(i, 2) == "--") {
            while (i < s.size() && s[i] != '\n') ++i;
            continue;
        }
        if (s.substr(i, 2) == "/*") {
            const size_t e = s.find("*/", i + 2);
            if (e == std::string_view::npos) throw SqlError("Unterminated comment");
            i = e + 2;
            continue;
        }
        Token t;
        t.begin = i;
        if (i >= s.size()) {
            t.end = i;
            out.push_back(t);
            return out;
        }
        const auto c = static_cast<unsigned char>(s[i]);
        if (c == '\'' || c == '"') {
            t.kind = c == '\'' ? Token::Kind::String : Token::Kind::QuotedIdent;
            for (++i;; ++i) {
                if (i >= s.size()) throw SqlError(c == '\'' ? "Unterminated string" : "Unterminated quoted name");
                if (static_cast<unsigned char>(s[i]) == c) {
                    if (i + 1 < s.size() && static_cast<unsigned char>(s[i + 1]) == c) ++i;   // doubled quote
                    else break;
                }
                t.text.push_back(s[i]);
            }
            ++i;
            if (t.kind == Token::Kind::QuotedIdent && t.text.empty()) throw SqlError("Empty quoted name");
        } else if (std::isdigit(c) || (c == '.' && i + 1 < s.size() && std::isdigit(static_cast<unsigned char>(s[i + 1])))) {
            t.kind = Token::Kind::Number;
            const auto digits = [&] { while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i; };
            digits();
            if (i < s.size() && s[i] == '.') { ++i; digits(); }
            if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
                ++i;
                if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
                if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) throw SqlError("Malformed number");
                digits();
            }
            if (i < s.size() && is_id(static_cast<unsigned char>(s[i]))) throw SqlError("Malformed number");
            t.text = std::string(s.substr(t.begin, i - t.begin));
        } else if (is_id(c)) {
            t.kind = Token::Kind::Ident;
            while (i < s.size() && is_id(static_cast<unsigned char>(s[i]))) ++i;
            t.text = std::string(s.substr(t.begin, i - t.begin));
            t.upper = to_upper(t.text);
        } else {
            t.kind = Token::Kind::Op;
            const std::string_view two = s.substr(i, 2);
            if (two == "<=" || two == ">=" || two == "!=" || two == "<>" || two == "||" || two == "==") {
                t.text = two == "<>" ? "!=" : two == "==" ? "=" : std::string(two);
                i += 2;
            } else if (std::string_view("+-*/%=<>(),.;").find(static_cast<char>(c)) != std::string_view::npos) {
                t.text = std::string(1, static_cast<char>(c));
                ++i;
            } else {
                throw SqlError(std::string("Unexpected character '") + static_cast<char>(c) + "'");
            }
        }
        t.end = i;
        out.push_back(std::move(t));
    }
}

// True once `text` ends with a ';' that is outside quotes and comments; used by
// the shell to decide whether to read another line.
inline bool statement_complete(std::string_view text) {
    try {
        const auto toks = tokenize(text);
        return toks.size() >= 2 && toks[toks.size() - 2].kind == Token::Kind::Op && toks[toks.size() - 2].text == ";";
    } catch (const SqlError& e) {
        return std::string_view(e.what()).substr(0, 12) != "Unterminated";
    }
}

// ---------------- parser ----------------

class Parser {
public:
    static std::vector<Statement> parse(std::string_view sql) {
        Parser p(sql);
        std::vector<Statement> out;
        while (true) {
            while (p.accept_op(";")) {}
            if (p.cur().kind == Token::Kind::End) return out;
            const size_t begin = p.cur().begin;
            Statement st = p.statement();
            if (p.cur().kind != Token::Kind::End && !p.is_op(";")) p.fail("Unexpected");
            st.text = std::string(sql.substr(begin, p.toks_[p.at_ - 1].end - begin));
            out.push_back(std::move(st));
        }
    }

private:
    static constexpr int kMaxDepth = 500;   // keeps recursion within a normal thread's stack

    explicit Parser(std::string_view sql) : sql_(sql), toks_(tokenize(sql)) {}

    std::string_view sql_;
    std::vector<Token> toks_;
    size_t at_ = 0;
    int nesting_ = 0;

    const Token& cur() const { return toks_[at_]; }
    const Token& peek(size_t n = 1) const { return toks_[std::min(at_ + n, toks_.size() - 1)]; }

    [[noreturn]] void fail(const std::string& what) const {
        if (cur().kind == Token::Kind::End) throw SqlError(what + " end of statement");
        throw SqlError(what + " near '" + std::string(sql_.substr(cur().begin, std::min<size_t>(24, sql_.size() - cur().begin))) + "'");
    }

    bool is_op(std::string_view o) const { return cur().kind == Token::Kind::Op && cur().text == o; }
    bool is_kw(std::string_view k) const { return cur().kind == Token::Kind::Ident && cur().upper == k; }
    bool accept_op(std::string_view o) { if (!is_op(o)) return false; ++at_; return true; }
    bool accept(std::string_view k) { if (!is_kw(k)) return false; ++at_; return true; }
    void expect_op(std::string_view o) { if (!accept_op(o)) fail("Expected '" + std::string(o) + "'"); }
    void expect(std::string_view k) { if (!accept(k)) fail("Expected " + std::string(k)); }

    static bool reserved(const std::string& u) {
        static const std::set<std::string> words = {
            "SELECT", "FROM", "WHERE", "GROUP", "HAVING", "ORDER", "BY", "LIMIT", "OFFSET", "JOIN", "INNER", "LEFT", "RIGHT",
            "FULL", "CROSS", "ON", "AS", "AND", "OR", "NOT", "IN", "IS", "LIKE", "BETWEEN", "NULL", "CASE", "WHEN", "THEN",
            "ELSE", "END", "DISTINCT", "UNION", "INSERT", "UPDATE", "DELETE", "CREATE", "DROP", "ALTER", "TABLE", "INTO",
            "VALUES", "SET", "EXISTS", "CAST", "PRIMARY", "UNIQUE", "TRUE", "FALSE", "DEFAULT"};
        return words.count(u) != 0;
    }

    std::string ident(const char* what) {
        if (cur().kind == Token::Kind::QuotedIdent || (cur().kind == Token::Kind::Ident && !reserved(cur().upper)))
            return toks_[at_++].text;
        fail(std::string("Expected ") + what);
    }
    std::string string_literal(const char* what) {
        if (cur().kind != Token::Kind::String) fail(std::string("Expected ") + what + " in quotes");
        return toks_[at_++].text;
    }
    uint64_t unsigned_number(const char* what, uint64_t max) {
        if (cur().kind != Token::Kind::Number) fail(std::string("Expected ") + what);
        uint64_t v = 0;
        for (char c : cur().text) {
            if (c < '0' || c > '9' || v > (max - uint64_t(c - '0')) / 10) fail(std::string("Bad ") + what);
            v = v * 10 + uint64_t(c - '0');
        }
        ++at_;
        return v;
    }
    std::vector<uint32_t> number_list() {
        std::vector<uint32_t> v;
        expect_op("(");
        do v.push_back(static_cast<uint32_t>(unsigned_number("a whole number", UINT32_MAX))); while (accept_op(","));
        expect_op(")");
        return v;
    }
    std::vector<std::string> name_list() {
        std::vector<std::string> v;
        expect_op("(");
        do v.push_back(ident("a column name")); while (accept_op(","));
        expect_op(")");
        return v;
    }

    // ---- statements ----

    Statement statement() {
        using K = Statement::Kind;
        Statement s;
        const auto simple = [&](K k) { s.kind = k; return s; };
        if (is_kw("SELECT")) { s.kind = K::Select; s.select = select(); return s; }
        if (accept("INSERT")) return insert();
        if (accept("UPDATE")) return update();
        if (accept("DELETE")) {
            expect("FROM");
            s.kind = K::Delete;
            s.table = ident("a table name");
            if (accept("WHERE")) s.where = expr();
            return s;
        }
        if (accept("CREATE")) return create();
        if (accept("DROP")) {
            if (accept("MEDIA")) { s.kind = K::DropMedia; s.id = unsigned_number("a media id", UINT64_MAX / 2); return s; }
            s.kind = is_kw("INDEX") ? K::DropIndex : K::DropTable;
            if (!accept("INDEX")) expect("TABLE");
            if (accept("IF")) { expect("EXISTS"); s.if_exists = true; }
            (s.kind == K::DropIndex ? s.name : s.table) = ident("a name");
            return s;
        }
        if (accept("ALTER")) return alter();
        if (accept("BEGIN")) { accept("TRANSACTION"); return simple(K::Begin); }
        if (accept("START")) { expect("TRANSACTION"); return simple(K::Begin); }
        if (accept("COMMIT") || accept("END")) { accept("TRANSACTION"); return simple(K::Commit); }
        if (accept("ROLLBACK")) { accept("TRANSACTION"); return simple(K::Rollback); }
        if (accept("CHECKPOINT")) return simple(K::Checkpoint);
        if (accept("SHOW")) { expect("TABLES"); return simple(K::ShowTables); }
        if (accept("DESCRIBE")) { s.kind = K::Describe; s.table = ident("a table name"); return s; }
        if (accept("COPY")) return copy();
        if (accept("IMPORT")) return import_media();
        if (accept("EXPORT")) {
            expect("MEDIA");
            s.kind = K::Export;
            s.id = unsigned_number("a media id", UINT64_MAX / 2);
            expect("TO");
            s.path = string_literal("a file name");
            if (accept("CLIP")) {
                s.numbers = number_list();
                if (s.numbers.size() != 8) throw SqlError("CLIP takes 8 numbers: x0, x1, y0, y1, z0, z1, t0, t1");
            }
            return s;
        }
        if (accept("SET")) {
            expect("STORAGE");
            s.kind = K::SetStorage;
            if (!is_kw("MAX") && !is_kw("LIVE") && !is_kw("STANDARD")) fail("Expected MAX, LIVE or STANDARD");
            s.word = toks_[at_++].upper;
            return s;
        }
        fail("Unsupported SQL statement");
    }

    Statement import_media() {
        Statement s;
        s.kind = Statement::Kind::Import;
        if (!is_kw("IMAGE") && !is_kw("VIDEO") && !is_kw("SCENE")) fail("Expected IMAGE, VIDEO or SCENE");
        s.word = toks_[at_++].upper;
        s.path = string_literal("a file name");
        expect("AS");
        s.name = string_literal("a label");
        if (accept("SIZE")) s.numbers = number_list();
        const size_t want = s.word == "IMAGE" ? 0 : s.word == "VIDEO" ? 4 : 5;
        if (s.numbers.size() != want) {
            if (want == 0) throw SqlError("IMPORT IMAGE reads the size from the PGM or PPM file; leave SIZE out");
            throw SqlError(want == 4 ? "IMPORT VIDEO needs SIZE (width, height, frames, channels)"
                                     : "IMPORT SCENE needs SIZE (width, height, depth, frames, channels)");
        }
        return s;
    }

    Statement copy() {
        Statement s;
        if (accept_op("(")) {
            s.select = select();
            expect_op(")");
            s.kind = Statement::Kind::CopyTo;
            expect("TO");
        } else {
            s.table = ident("a table name");
            s.kind = is_kw("FROM") ? Statement::Kind::CopyFrom : Statement::Kind::CopyTo;
            if (!accept("FROM")) expect("TO");
        }
        s.path = string_literal("a file name");
        s.header = accept("HEADER");
        return s;
    }

    ColType column_type() {
        const std::string t = to_upper(ident("a column type"));
        ColType type;
        if (t == "INT" || t == "INT64" || t == "INTEGER" || t == "BIGINT" || t == "SMALLINT" || t == "BOOLEAN" || t == "BOOL") type = ColType::Int64;
        else if (t == "DOUBLE" || t == "FLOAT" || t == "REAL") { type = ColType::Double; accept("PRECISION"); }
        else if (t == "TEXT" || t == "VARCHAR" || t == "CHAR" || t == "STRING") type = ColType::Text;
        else if (t == "BBOX" || t == "BBOX3D") type = ColType::BBox3D;
        else throw SqlError("Unknown column type: " + t);
        if (type == ColType::Text && accept_op("(")) {   // VARCHAR(80): accepted, not enforced
            unsigned_number("a length", UINT32_MAX);
            expect_op(")");
        }
        return type;
    }

    ColumnSpec column_spec() {
        ColumnSpec c;
        c.name = ident("a column name");
        c.type = column_type();
        while (true) {
            if (accept("NOT")) { expect("NULL"); c.not_null = true; }
            else if (accept("NULL")) {}
            else if (accept("PRIMARY")) { expect("KEY"); c.primary_key = true; }
            else if (accept("UNIQUE")) c.unique = true;
            else if (accept("AUTOINCREMENT") || accept("AUTO_INCREMENT")) c.autoincrement = true;
            else if (accept("DEFAULT")) c.default_value = unary();
            else return c;
        }
    }

    Statement create() {
        Statement s;
        s.unique = accept("UNIQUE");
        if (s.unique || is_kw("INDEX")) {
            expect("INDEX");
            s.kind = Statement::Kind::CreateIndex;
            if (accept("IF")) { expect("NOT"); expect("EXISTS"); s.if_exists = true; }
            s.name = ident("an index name");
            expect("ON");
            s.table = ident("a table name");
            s.column_names = name_list();
            return s;
        }
        expect("TABLE");
        s.kind = Statement::Kind::CreateTable;
        if (accept("IF")) { expect("NOT"); expect("EXISTS"); s.if_exists = true; }
        s.table = ident("a table name");
        s.table_keys.emplace_back();
        expect_op("(");
        do {
            if (accept("PRIMARY")) {
                expect("KEY");
                if (!s.table_keys[0].empty()) throw SqlError("A table has one PRIMARY KEY");
                s.table_keys[0] = name_list();
            } else if (accept("UNIQUE")) {
                s.table_keys.push_back(name_list());
            } else {
                s.columns.push_back(column_spec());
            }
        } while (accept_op(","));
        expect_op(")");
        return s;
    }

    Statement alter() {
        Statement s;
        expect("TABLE");
        s.table = ident("a table name");
        if (accept("ADD")) {
            accept("COLUMN");
            s.kind = Statement::Kind::AlterAdd;
            s.columns.push_back(column_spec());
        } else if (accept("DROP")) {
            accept("COLUMN");
            s.kind = Statement::Kind::AlterDrop;
            s.name = ident("a column name");
        } else {
            expect("RENAME");
            if (accept("TO")) {
                s.kind = Statement::Kind::AlterRename;
                s.name = ident("a table name");
            } else {
                accept("COLUMN");
                s.kind = Statement::Kind::AlterRenameColumn;
                s.column_names.push_back(ident("a column name"));
                expect("TO");
                s.column_names.push_back(ident("a column name"));
            }
        }
        return s;
    }

    Statement insert() {
        Statement s;
        s.kind = Statement::Kind::Insert;
        expect("INTO");
        s.table = ident("a table name");
        if (is_op("(")) s.column_names = name_list();
        if (is_kw("SELECT")) { s.select = select(); return s; }
        expect("VALUES");
        do {
            std::vector<ExprPtr> row;
            expect_op("(");
            do row.push_back(expr()); while (accept_op(","));
            expect_op(")");
            s.rows.push_back(std::move(row));
        } while (accept_op(","));
        return s;
    }

    Statement update() {
        Statement s;
        s.kind = Statement::Kind::Update;
        s.table = ident("a table name");
        expect("SET");
        do {
            std::string c = ident("a column name");
            expect_op("=");
            s.sets.emplace_back(std::move(c), expr());
        } while (accept_op(","));
        if (accept("WHERE")) s.where = expr();
        return s;
    }

    std::string optional_alias() {
        if (accept("AS")) return ident("an alias");
        if (cur().kind == Token::Kind::QuotedIdent || (cur().kind == Token::Kind::Ident && !reserved(cur().upper))) return toks_[at_++].text;
        return {};
    }

    FromItem from_item() {
        FromItem f;
        if (accept_op("(")) {
            f.sub = select();
            expect_op(")");
            f.alias = optional_alias();
            if (f.alias.empty()) fail("Expected an alias for the subquery");
            f.table = f.alias;
            return f;
        }
        f.table = ident("a table name");
        if (accept_op("(")) {
            f.is_call = true;
            if (!is_op(")")) do f.call_args.push_back(expr()); while (accept_op(","));
            expect_op(")");
        }
        f.alias = optional_alias();
        if (f.alias.empty()) f.alias = f.table;
        return f;
    }

    struct Nest {
        Parser& p;
        explicit Nest(Parser& q) : p(q) {
            if (++p.nesting_ > kMaxDepth / 4) { --p.nesting_; throw SqlError("Expression is nested too deeply"); }
        }
        ~Nest() { --p.nesting_; }
    };

    std::shared_ptr<SelectStmt> select() {
        const Nest nest(*this);
        expect("SELECT");
        auto s = std::make_shared<SelectStmt>();
        s->distinct = accept("DISTINCT");
        if (!s->distinct) accept("ALL");
        do {
            SelectItem it;
            if (accept_op("*")) {
                it.star = true;
            } else if (cur().kind != Token::Kind::Op && peek().kind == Token::Kind::Op && peek().text == "." &&
                       peek(2).kind == Token::Kind::Op && peek(2).text == "*") {
                it.star = true;
                it.star_table = ident("a table name");
                at_ += 2;
            } else {
                const size_t b = cur().begin;
                it.expr = expr();
                it.text = std::string(sql_.substr(b, toks_[at_ - 1].end - b));
                it.alias = optional_alias();
            }
            s->items.push_back(std::move(it));
        } while (accept_op(","));
        if (accept("FROM")) {
            s->from.push_back(from_item());
            while (true) {
                FromItem f;
                if (accept_op(",")) {
                    f = from_item();
                    f.join = FromItem::Join::Inner;
                } else if (accept("CROSS")) {
                    expect("JOIN");
                    f = from_item();
                    f.join = FromItem::Join::Inner;
                } else if (is_kw("JOIN") || is_kw("INNER") || is_kw("LEFT")) {
                    const bool left = accept("LEFT");
                    if (left) accept("OUTER"); else accept("INNER");
                    expect("JOIN");
                    f = from_item();
                    f.join = left ? FromItem::Join::Left : FromItem::Join::Inner;
                    expect("ON");
                    f.on = expr();
                } else if (is_kw("RIGHT") || is_kw("FULL")) {
                    throw SqlError("RIGHT and FULL joins are not supported; swap the tables and use LEFT JOIN");
                } else {
                    break;
                }
                s->from.push_back(std::move(f));
            }
        }
        if (accept("WHERE")) s->where = expr();
        if (accept("GROUP")) {
            expect("BY");
            do s->group_by.push_back(expr()); while (accept_op(","));
        }
        if (accept("HAVING")) s->having = expr();
        if (is_kw("UNION")) throw SqlError("UNION is not supported");
        if (accept("ORDER")) {
            expect("BY");
            do {
                OrderItem o;
                o.expr = expr();
                if (accept("DESC")) o.desc = true; else accept("ASC");
                s->order_by.push_back(std::move(o));
            } while (accept_op(","));
        }
        if (accept("LIMIT")) s->limit = expr();
        if (accept("OFFSET")) s->offset = expr();
        return s;
    }

    // ---- expressions, loosest binding first ----

    static ExprPtr finish(Expr e) {
        int d = 0;
        for (const auto& a : e.args) d = std::max(d, a->depth);
        e.depth = d + 1;
        if (e.depth > kMaxDepth) throw SqlError("Expression is nested too deeply");
        return std::make_shared<Expr>(std::move(e));
    }
    static ExprPtr make(Expr::Kind k, std::string op, std::vector<ExprPtr> args, bool negated = false) {
        Expr e;
        e.kind = k;
        e.op = std::move(op);
        e.args = std::move(args);
        e.negated = negated;
        return finish(std::move(e));
    }
    static ExprPtr literal(CellValue v) {
        Expr e;
        e.value = std::move(v);
        return finish(std::move(e));
    }

    // AND and OR chains are built as balanced trees, so a long list of
    // conditions does not count as deep nesting.
    static ExprPtr chain(const std::string& op, std::vector<ExprPtr> v) {
        while (v.size() > 1) {
            std::vector<ExprPtr> next;
            for (size_t i = 0; i + 1 < v.size(); i += 2) next.push_back(make(Expr::Kind::Binary, op, {v[i], v[i + 1]}));
            if (v.size() % 2) next.push_back(v.back());
            v = std::move(next);
        }
        return v.front();
    }

    ExprPtr expr() {
        const Nest nest(*this);
        std::vector<ExprPtr> v{and_expr()};
        while (accept("OR")) v.push_back(and_expr());
        return chain("OR", std::move(v));
    }
    ExprPtr and_expr() {
        std::vector<ExprPtr> v{not_expr()};
        while (accept("AND")) v.push_back(not_expr());
        return chain("AND", std::move(v));
    }
    ExprPtr not_expr() {
        if (!is_kw("NOT")) return comparison();
        const Nest nest(*this);
        ++at_;
        return make(Expr::Kind::Unary, "NOT", {not_expr()});
    }
    ExprPtr comparison() {
        ExprPtr l = additive();
        while (true) {
            if (cur().kind == Token::Kind::Op &&
                (is_op("=") || is_op("!=") || is_op("<") || is_op("<=") || is_op(">") || is_op(">="))) {
                const std::string op = toks_[at_++].text;
                l = make(Expr::Kind::Binary, op, {l, additive()});
                continue;
            }
            if (accept("IS")) {
                const bool neg = accept("NOT");
                expect("NULL");
                l = make(Expr::Kind::IsNull, "", {l}, neg);
                continue;
            }
            const bool neg = is_kw("NOT") && peek().kind == Token::Kind::Ident &&
                             (peek().upper == "IN" || peek().upper == "LIKE" || peek().upper == "BETWEEN");
            if (neg) ++at_;
            if (accept("IN")) {
                Expr e;
                e.kind = Expr::Kind::In;
                e.negated = neg;
                e.args.push_back(l);
                expect_op("(");
                if (is_kw("SELECT")) e.sub = select();
                else do e.args.push_back(expr()); while (accept_op(","));
                expect_op(")");
                l = finish(std::move(e));
                continue;
            }
            if (accept("LIKE")) { l = make(Expr::Kind::Like, "", {l, additive()}, neg); continue; }
            if (accept("BETWEEN")) {
                ExprPtr lo = additive();
                expect("AND");
                l = make(Expr::Kind::Between, "", {l, lo, additive()}, neg);
                continue;
            }
            return l;
        }
    }
    ExprPtr additive() {
        ExprPtr l = multiplicative();
        while (is_op("+") || is_op("-") || is_op("||")) {
            const std::string op = toks_[at_++].text;
            l = make(Expr::Kind::Binary, op, {l, multiplicative()});
        }
        return l;
    }
    ExprPtr multiplicative() {
        ExprPtr l = unary();
        while (is_op("*") || is_op("/") || is_op("%")) {
            const std::string op = toks_[at_++].text;
            l = make(Expr::Kind::Binary, op, {l, unary()});
        }
        return l;
    }
    ExprPtr unary() {
        const Nest nest(*this);
        if (accept_op("+")) return unary();
        if (accept_op("-")) {
            if (cur().kind == Token::Kind::Number) return literal(number(toks_[at_++].text, true));
            return make(Expr::Kind::Unary, "-", {unary()});
        }
        return primary();
    }

    static CellValue number(const std::string& text, bool negative) {
        if (text.find_first_of(".eE") != std::string::npos) {
            const double d = std::strtod(text.c_str(), nullptr);
            if (!std::isfinite(d)) throw SqlError("Number out of range: " + text);
            return negative ? -d : d;
        }
        const uint64_t limit = negative ? uint64_t(1) << 63 : uint64_t(INT64_MAX);
        uint64_t v = 0;
        for (char c : text) {
            const auto digit = uint64_t(c - '0');
            if (v > (limit - digit) / 10) throw SqlError("Integer out of range: " + text);
            v = v * 10 + digit;
        }
        if (!negative) return static_cast<int64_t>(v);
        return v == (uint64_t(1) << 63) ? INT64_MIN : -static_cast<int64_t>(v);
    }

    ExprPtr primary() {
        const Token t = cur();
        if (t.kind == Token::Kind::Number) { ++at_; return literal(number(t.text, false)); }
        if (t.kind == Token::Kind::String) { ++at_; return literal(t.text); }
        if (accept_op("(")) {
            ExprPtr e;
            if (is_kw("SELECT")) {
                Expr q;
                q.kind = Expr::Kind::Subquery;
                q.sub = select();
                e = finish(std::move(q));
            } else {
                e = expr();
            }
            expect_op(")");
            return e;
        }
        if (accept("NULL")) return literal(Null{});
        if (accept("TRUE")) return literal(int64_t(1));
        if (accept("FALSE")) return literal(int64_t(0));
        if (accept("EXISTS")) {
            Expr q;
            q.kind = Expr::Kind::Exists;
            expect_op("(");
            q.sub = select();
            expect_op(")");
            return finish(std::move(q));
        }
        if (accept("CAST")) {
            Expr c;
            c.kind = Expr::Kind::Cast;
            expect_op("(");
            c.args.push_back(expr());
            expect("AS");
            c.cast_to = column_type();
            expect_op(")");
            return finish(std::move(c));
        }
        if (accept("CASE")) {
            Expr c;
            c.kind = Expr::Kind::Case;
            if (!is_kw("WHEN")) { c.has_operand = true; c.args.push_back(expr()); }
            if (!is_kw("WHEN")) fail("Expected WHEN");
            while (accept("WHEN")) {
                c.args.push_back(expr());
                expect("THEN");
                c.args.push_back(expr());
            }
            if (accept("ELSE")) { c.has_else = true; c.args.push_back(expr()); }
            expect("END");
            return finish(std::move(c));
        }
        Expr e;
        if (t.kind == Token::Kind::Ident && peek().kind == Token::Kind::Op && peek().text == "(" && !reserved(t.upper)) {
            at_ += 2;
            e.kind = Expr::Kind::Func;
            e.name = t.upper;
            if (accept_op("*")) {
                e.star = true;
            } else if (!is_op(")")) {
                e.distinct = accept("DISTINCT");
                do e.args.push_back(expr()); while (accept_op(","));
            }
            expect_op(")");
            return finish(std::move(e));
        }
        e.kind = Expr::Kind::Column;
        e.name = ident("an expression");
        if (accept_op(".")) {
            e.table = std::move(e.name);
            e.name = ident("a column name");
        }
        return finish(std::move(e));
    }
};

} // namespace briansdb::sql
