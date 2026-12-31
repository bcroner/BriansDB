// SQL engine tests, in memory. tests/sql_vs_sqlite.py compares random queries with SQLite.
#include "check.hpp"
#include "sql_engine.hpp"
#include <random>
#include <string>

using namespace briansdb::sql;

// A result as one line of text: rows separated by ';', cells by ','.
static std::string show(const QueryResult& r) {
    std::string s;
    for (const auto& row : r.rows) {
        if (!s.empty()) s += ';';
        for (size_t i = 0; i < row.size(); ++i) s += (i ? "," : "") + value_text(row[i]);
    }
    return s;
}

int main() {
    // The original example.
    {
        BriansSqlEngine db;
        db.execute("CREATE TABLE assets (id INT64, title TEXT, modality TEXT, vertices INT64, bbox BBOX3D);");
        db.execute("INSERT INTO assets VALUES (1, 'OrbitalStation', 'Scene3D', 12400, BBOX(-2.0, -2.0, -2.0, 2.0, 2.0, 2.0));");
        db.execute("INSERT INTO assets VALUES (2, 'DistantNebula', 'Scene3D', 8200, BBOX(50.0, 50.0, 50.0, 90.0, 90.0, 90.0));");
        db.execute("INSERT INTO assets VALUES (3, 'CyberHarbor', 'Scene4D', 34000, BBOX(-1.0, -1.0, -1.0, 1.5, 1.5, 1.5));");
        CHECK(show(db.execute("SELECT id, title FROM assets WHERE vertices > 10000;")) == "1,OrbitalStation;3,CyberHarbor");
        CHECK(show(db.execute("SELECT id FROM assets WHERE WITHIN_BBOX(bbox, -1.5, -1.5, -1.5, 1.5, 1.5, 1.5);")) == "1;3");
        CHECK(!db.get_table("assets").compress_columnar_igdc().empty());
    }

    BriansSqlEngine db;
    const auto q = [&](const std::string& s) { return show(db.execute(s)); };

    // Literals, operators, functions.
    CHECK(q("SELECT 1 + 2 * 3, (1 + 2) * 3, 7 / 2, -7 / 2, 7 % 3, 7 / 2.0") == "7,9,3,-3,1,3.5");
    CHECK(q("SELECT 'it''s', 'a' || 1 || 2.5, NULL || 'x'") == "it's,a12.5,NULL");
    CHECK(q("SELECT -9223372036854775808, 9223372036854775807") == "-9223372036854775808,9223372036854775807");
    CHECK(q("SELECT 9007199254740993 = 9007199254740992.0, 2 = 2.0") == "0,1");
    CHECK(q("SELECT NULL = NULL, NULL AND 0, NULL OR 1, NOT NULL, NULL IS NULL, 1 IS NOT NULL") == "NULL,0,1,NULL,1,1");
    CHECK(q("SELECT 1 IN (1, NULL), 2 IN (1, NULL), 2 NOT IN (1, 3), NULL IN (1)") == "1,NULL,1,NULL");
    CHECK(q("SELECT 'Hello' LIKE 'h%O', 'a%b' LIKE 'a_b', 'caf\xC3\xA9' LIKE 'caf_', 'abc' NOT LIKE '%c'") == "1,1,1,0");
    CHECK(q("SELECT LENGTH('caf\xC3\xA9'), SUBSTR('caf\xC3\xA9s', 4, 1), SUBSTR('hello', -3), SUBSTR('hello', 2, 3), SUBSTR('hi', 9)") ==
          "4,\xC3\xA9,llo,ell,");
    CHECK(q("SELECT CASE 3 WHEN 1 THEN 'a' WHEN 3 THEN 'c' END, CASE WHEN 1 > 2 THEN 1 ELSE 0 END, CASE WHEN NULL THEN 1 END") == "c,0,NULL");
    CHECK(q("SELECT CAST('42' AS INT), CAST(' 2.5 ' AS DOUBLE), CAST(3.9 AS INT), CAST(7 AS TEXT)") == "42,2.5,3,7");
    CHECK(q("SELECT ROUND(2.567, 2), ROUND(2.5), ABS(-4), COALESCE(NULL, 5), NULLIF(3, 3), MIN(4, 2, 9), FLOOR(-1.5)") == "2.57,3.0,4,5,NULL,2,-2.0");
    CHECK(q("SELECT 0.1, 1e300, 1.0, 1.0 / 3") == "0.1,1e+300,1.0,0.3333333333333333");
    CHECK(q("SELECT BBOX_VOLUME(BBOX(0,0,0,2,3,4)), BBOX_CONTAINS(BBOX(0,0,0,9,9,9), BBOX(1,1,1,2,2,2)), "
            "BBOX_INTERSECTS(BBOX(0,0,0,1,1,1), BBOX(2,2,2,3,3,3))") == "24.0,1,0");
    CHECK(q("/* note */ SELECT 1 -- end\n;") == "1");
    CHECK_THROWS(q("SELECT 9223372036854775807 + 1"), "overflow");
    CHECK_THROWS(q("SELECT -9223372036854775808 / -1"), "overflow");
    CHECK_THROWS(q("SELECT 9223372036854775808"), "out of range");
    CHECK_THROWS(q("SELECT 1 / 0"), "Division by zero");
    CHECK_THROWS(q("SELECT 'a' < 1"), "different types");
    CHECK_THROWS(q("SELECT BBOX(2,0,0,1,1,1)"), "larger than its maximum");
    CHECK_THROWS(q("SELECT CAST('4x' AS INT)"), "Not a valid INT64");

    // Definitions, defaults, constraints.
    q("CREATE TABLE Person (id INT64 PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, age INT64 DEFAULT 30, email TEXT UNIQUE)");
    CHECK(db.execute("INSERT INTO person (name) VALUES ('Ann'), ('Bob')").status_message == "INSERTED 2 ROWS INTO Person");
    q("INSERT INTO PERSON (id, name, age, email) VALUES (10, 'Cy', NULL, 'c@x')");
    q("INSERT INTO person (name, email) VALUES ('Di', 'd@x')");
    CHECK(q("SELECT * FROM person") == "1,Ann,30,NULL;2,Bob,30,NULL;10,Cy,NULL,c@x;11,Di,30,d@x");
    CHECK_THROWS(q("INSERT INTO person (id, name) VALUES (50, 'ok'), (1, 'dup')"), "Duplicate primary key in Person: id = 1");
    CHECK_THROWS(q("INSERT INTO person (name, email) VALUES ('x', 'z@x'), ('y', 'z@x')"), "Duplicate value for unique column");
    CHECK_THROWS(q("INSERT INTO person (age) VALUES (3)"), "cannot be NULL");
    CHECK_THROWS(q("INSERT INTO person (name, age) VALUES ('x', 'old')"), "cannot hold 'old'");
    CHECK_THROWS(q("INSERT INTO person VALUES (1, 'x')"), "Column count mismatch");
    CHECK(q("SELECT COUNT(*) FROM person") == "4");   // failed statements left nothing behind
    q("INSERT INTO person (name) VALUES ('Ed')");
    CHECK(q("SELECT MAX(id) FROM person") == "12");
    CHECK_THROWS(q("CREATE TABLE person (x INT)"), "already exists");
    CHECK_THROWS(q("CREATE TABLE z (x INT, X TEXT)"), "defined twice");
    CHECK_THROWS(q("SELECT * FROM nobody"), "Unknown table");
    CHECK_THROWS(q("SELECT nothing FROM person"), "Unknown column");

    // UPDATE and DELETE.
    CHECK(db.execute("UPDATE person SET age = age + 1, name = name || '!' WHERE id < 3").status_message == "UPDATED 2 ROWS IN Person");
    CHECK(q("SELECT name, age FROM person WHERE id < 3") == "Ann!,31;Bob!,31");
    q("UPDATE person SET id = id + 1");               // keys may shift through each other
    CHECK(q("SELECT id FROM person ORDER BY id") == "2;3;11;12;13");
    CHECK_THROWS(q("UPDATE person SET id = 3 WHERE id > 10"), "Duplicate primary key");
    CHECK_THROWS(q("UPDATE person SET name = NULL"), "cannot be NULL");
    CHECK(db.execute("DELETE FROM person WHERE name LIKE '%!'").status_message == "DELETED 2 ROWS FROM Person");
    CHECK(q("SELECT id FROM person WHERE id = 12") == "12");   // the index follows moved rows

    // Joins, grouping, subqueries, ordering.
    q("CREATE TABLE d (id INT64 PRIMARY KEY, name TEXT); CREATE TABLE e (name TEXT, dept INT64, pay DOUBLE)");
    q("INSERT INTO d VALUES (1, 'Lab'), (2, 'Shop'), (3, 'Empty')");
    q("INSERT INTO e VALUES ('a', 1, 10), ('b', 1, 20), ('c', 2, 5), ('x', NULL, 1)");
    CHECK(q("SELECT e.name, d.name FROM e JOIN d ON e.dept = d.id ORDER BY 1") == "a,Lab;b,Lab;c,Shop");
    CHECK(q("SELECT d.name, COUNT(e.name) n, SUM(pay) FROM d LEFT JOIN e ON e.dept = d.id GROUP BY d.name ORDER BY n DESC, d.name") ==
          "Lab,2,30.0;Shop,1,5.0;Empty,0,NULL");
    CHECK(q("SELECT d.name FROM d LEFT JOIN e ON e.dept = d.id WHERE e.name IS NULL") == "Empty");
    CHECK(q("SELECT dept, AVG(pay) FROM e GROUP BY dept HAVING COUNT(*) > 1") == "1,15.0");
    CHECK(q("SELECT COUNT(*), COUNT(dept), COUNT(DISTINCT dept), MIN(name), SUM(dept) FROM e") == "4,3,2,a,4");
    CHECK(q("SELECT COUNT(*), SUM(pay) FROM e WHERE pay > 99") == "0,NULL");
    CHECK(q("SELECT name FROM e WHERE dept IN (SELECT id FROM d WHERE name = 'Lab') ORDER BY pay DESC") == "b;a");
    CHECK(q("SELECT name FROM e WHERE pay = (SELECT MAX(pay) FROM e)") == "b");
    CHECK(q("SELECT t.n FROM (SELECT dept, COUNT(*) n FROM e GROUP BY dept) t WHERE t.dept = 1") == "2");
    CHECK(q("SELECT a.name || b.name FROM e a, e b WHERE a.dept = b.dept AND a.name < b.name") == "ab");
    CHECK(q("SELECT DISTINCT dept FROM e ORDER BY dept") == "NULL;1;2");
    CHECK(q("SELECT name FROM e ORDER BY name LIMIT 2 OFFSET 1") == "b;c");
    CHECK(q("SELECT d.* FROM d WHERE EXISTS (SELECT 1 FROM e WHERE pay > 15) ORDER BY id LIMIT 1") == "1,Lab");
    CHECK_THROWS(q("SELECT name FROM e JOIN d ON e.dept = d.id"), "ambiguous");
    CHECK_THROWS(q("SELECT name, COUNT(*) FROM e"), "GROUP BY");
    CHECK_THROWS(q("SELECT name FROM e WHERE COUNT(*) > 1"), "not allowed here");
    CHECK_THROWS(q("SELECT (SELECT id FROM d)"), "more than one row");

    // INSERT ... SELECT, ALTER, DROP.
    q("CREATE TABLE copy (n TEXT, p DOUBLE); INSERT INTO copy SELECT name, pay FROM e WHERE pay > 5");
    q("ALTER TABLE copy ADD COLUMN ok INT64 NOT NULL DEFAULT 1; ALTER TABLE copy RENAME COLUMN n TO who; ALTER TABLE copy DROP COLUMN p");
    CHECK(q("SELECT * FROM copy ORDER BY who") == "a,1;b,1");
    q("ALTER TABLE copy RENAME TO kept");
    CHECK_THROWS(q("SELECT * FROM copy"), "Unknown table");
    CHECK(db.execute("DESCRIBE kept").rows.size() == 2);
    q("DROP TABLE kept; DROP TABLE IF EXISTS kept");
    CHECK_THROWS(q("DROP TABLE kept"), "Unknown table");

    // Transactions.
    q("BEGIN; DELETE FROM e; CREATE TABLE gone (x INT); INSERT INTO d VALUES (9, 'Nine')");
    CHECK(q("SELECT COUNT(*) FROM e") == "0");
    q("ROLLBACK");
    CHECK(q("SELECT COUNT(*) FROM e") == "4");
    CHECK(q("SELECT COUNT(*) FROM d WHERE id = 9") == "0");
    CHECK_THROWS(q("SELECT * FROM gone"), "Unknown table");
    q("BEGIN; UPDATE d SET name = 'L' WHERE id = 1");
    CHECK_THROWS(q("INSERT INTO d VALUES (1, 'again')"), "Duplicate");   // the transaction goes on
    q("COMMIT");
    CHECK(q("SELECT name FROM d WHERE id = 1") == "L");
    CHECK_THROWS(q("COMMIT"), "No transaction");

    // Text that must be refused, not misread.
    for (const char* bad : {"SELECT", "SELECT 1 FROM", "SELEC 1", "SELECT 1 2", "INSERT INTO d VALUES (1", "SELECT 'open", "SELECT * FROM d WHERE",
                            "SELECT 1.2.3", "SELECT 12abc", "UPDATE d SET", "SELECT @", "CREATE TABLE t ()", "SELECT /* open", "SELECT COUNT(DISTINCT) FROM d",
                            "SELECT * FROM d ORDER BY 9", "SELECT 1 LIMIT -1", "CREATE TABLE t (x BLOB)", "SELECT NOPE(1)", "SELECT * FROM d UNION SELECT 1, 2"})
        CHECK_THROWS(q(bad), "");
    {
        std::string deep = "SELECT " + std::string(100000, '(') + "1" + std::string(100000, ')');
        CHECK_THROWS(q(deep), "nested too deeply");
        std::string sum = "SELECT 1", ors = "SELECT 1 = 2";
        for (int i = 0; i < 100000; ++i) sum += "+1";
        CHECK_THROWS(q(sum), "nested too deeply");
        for (int i = 0; i < 20000; ++i) ors += " OR 1 = 2";
        CHECK(q(ors) == "0");
    }

    // Indexes: the same answers, fewer rows read.
    {
        std::mt19937 rng(4);
        q("CREATE TABLE big (id INT64 PRIMARY KEY, grp INT64, box BBOX3D)");
        std::string ins = "INSERT INTO big VALUES ";
        for (int i = 0; i < 5000; ++i) {
            const int x = int(rng() % 1000), y = int(rng() % 1000), z = int(rng() % 1000);
            ins += (i ? ",(" : "(") + std::to_string(i) + "," + std::to_string(rng() % 100) + ",BBOX(" + std::to_string(x) + "," + std::to_string(y) + "," +
                   std::to_string(z) + "," + std::to_string(x + 20) + "," + std::to_string(y + 20) + "," + std::to_string(z + 20) + "))";
        }
        q(ins);
        const std::vector<std::string> tests = {
            "SELECT id FROM big WHERE grp = 7", "SELECT id FROM big WHERE grp > 97", "SELECT id FROM big WHERE grp BETWEEN 3 AND 4",
            "SELECT id FROM big WHERE WITHIN_BBOX(box, 100, 100, 100, 200, 200, 200)",
            "SELECT id FROM big WHERE BBOX_INTERSECTS(BBOX(0, 0, 0, 90, 999, 90), box)"};
        std::vector<std::string> plain;
        for (const auto& t : tests) { const auto r = db.execute(t); CHECK(r.rows_examined == 5000); plain.push_back(show(r)); }
        q("CREATE INDEX by_grp ON big (grp); CREATE INDEX by_box ON big (box)");
        for (size_t i = 0; i < tests.size(); ++i) {
            const auto r = db.execute(tests[i]);
            CHECK(show(r) == plain[i]);
            CHECK(!r.rows.empty() && r.rows_examined < 500);
        }
        CHECK(db.execute("SELECT * FROM big WHERE id = 4321").rows_examined == 1);
        // Still right after changes that move rows and boxes.
        q("DELETE FROM big WHERE id % 7 = 0; UPDATE big SET box = BBOX(150,150,150,151,151,151), grp = 7 WHERE id % 500 = 1");
        q("INSERT INTO big VALUES (9001, 7, BBOX(150,150,150,160,160,160))");
        std::vector<std::string> indexed;
        for (const auto& t : tests) indexed.push_back(q(t));
        q("DROP INDEX by_grp; DROP INDEX by_box");
        for (size_t i = 0; i < tests.size(); ++i) CHECK(q(tests[i]) == indexed[i]);
    }

    // Column storage: every type, NULLs, extremes, more than one chunk; and damaged bytes.
    {
        BriansSqlEngine s;
        s.execute("CREATE TABLE t (id INT64 PRIMARY KEY, n INT64, d DOUBLE DEFAULT 2.5, s TEXT, b BBOX, UNIQUE (n, s))");
        std::string ins;
        for (int i = 0; i < 70000; ++i)
            ins += (i ? "," : "INSERT INTO t VALUES ") + std::string("(") + std::to_string(i) + "," + (i % 5 ? std::to_string(i * 31LL - 40000) : "NULL") + "," +
                   (i % 3 ? std::to_string(i / 8.0) : "NULL") + ",'" + (i % 4 ? "name " + std::to_string(i % 97) : "") + "'," + (i % 2 ? "BBOX(0,0,0,1,2,3)" : "NULL") + ")";
        s.execute(ins);
        s.execute("INSERT INTO t VALUES (-9223372036854775808, 9223372036854775807, -1e308, NULL, NULL), (9223372036854775807, NULL, 5e-324, '', NULL)");
        const auto bytes = s.get_table("t").compress_columnar_igdc();
        const Table back = Table::from_columnar_igdc(bytes);
        const Table& t = s.get_table("t");
        CHECK(back.rows.size() == t.rows.size() && back.columns.size() == 5 && back.indexes.size() == 2);
        bool same = true;
        for (size_t i = 0; i < t.rows.size(); ++i)
            for (size_t c = 0; c < 5; ++c)
                same = same && t.rows[i][c].index() == back.rows[i][c].index() && compare_values(t.rows[i][c], back.rows[i][c]) == 0;
        CHECK(same);
        CHECK(back.compress_columnar_igdc() == bytes);
        std::printf("70,002 rows: %zu bytes of SQL, %zu stored\n", ins.size(), bytes.size());
        s.execute("DELETE FROM t WHERE id > 40 OR id < 0");
        const auto small = s.get_table("t").compress_columnar_igdc();
        std::mt19937 rng(9);
        for (int k = 0; k < 3000; ++k) {
            auto bad = small;
            if (k % 4 == 0) bad.resize(rng() % bad.size());
            else bad[rng() % bad.size()] = uint8_t(rng());
            try { (void)Table::from_columnar_igdc(bad); } catch (const std::exception&) {}
        }
        CHECK(Table::from_columnar_igdc(small).rows.size() == 41);
    }
    return report("SQL engine");
}
