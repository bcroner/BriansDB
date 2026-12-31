// Database file tests: persistence, the journal, damage, locking, media in SQL, CSV.
#include "check.hpp"
#include "database.hpp"
#include <filesystem>
#include <fstream>
#include <random>
#include <string>

using briansdb::Database;
using briansdb::sql::value_text;
namespace fs = std::filesystem;

static std::string show(const Database::QueryResult& r) {
    std::string s;
    for (const auto& row : r.rows) {
        if (!s.empty()) s += ';';
        for (size_t i = 0; i < row.size(); ++i) s += (i ? "," : "") + value_text(row[i]);
    }
    return s;
}
static std::vector<uint8_t> read_all(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}
static void write_all(const fs::path& p, const std::vector<uint8_t>& b) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(b.data()), std::streamsize(b.size()));
}
static std::string quote(const fs::path& p) { return "'" + p.generic_string() + "'"; }

int main(int argc, char** argv) {
    const fs::path data = argc > 1 ? fs::path(argv[1]) : fs::path("tests/data");
    const fs::path dir = fs::temp_directory_path() / ("briansdb_test_" + std::to_string(std::random_device{}()));
    fs::create_directories(dir);
    const std::string file = (dir / "a.bdb").string(), journal = file + "-journal";

    // Tables, keys, defaults and automatic numbers survive closing.
    {
        Database db(file);
        CHECK(fs::exists(file));
        db.execute("CREATE TABLE t (id INT64 PRIMARY KEY AUTOINCREMENT, s TEXT UNIQUE, d DOUBLE DEFAULT 1.5, b BBOX); CREATE INDEX ib ON t (b)");
        db.execute("INSERT INTO t (s, b) VALUES ('one', BBOX(0,0,0,1,1,1)), ('two', NULL)");
        db.execute("BEGIN; INSERT INTO t (s) VALUES ('three'); COMMIT; BEGIN; DELETE FROM t");   // left open
    }
    CHECK(!fs::exists(journal) && !fs::exists(file + ".lock") && !fs::exists(file + ".tmp"));
    {
        Database db(file);
        CHECK(db.recovered_statements() == 0);
        CHECK(show(db.execute("SELECT id, s, d FROM t")) == "1,one,1.5;2,two,1.5;3,three,1.5");
        CHECK_THROWS(db.execute("INSERT INTO t (s) VALUES ('two')"), "Duplicate");
        CHECK(db.execute("SELECT s FROM t WHERE WITHIN_BBOX(b, 0,0,0,9,9,9)").rows_examined == 1);
        CHECK_THROWS(Database(file), "open in another process");
    }

    // What a crash leaves: the .bdb of the last checkpoint and a journal.
    // Cut or damage the journal anywhere: whole statements come back, in order,
    // up to the damage, and transactions are all or nothing.
    {
        const fs::path crash = dir / "crash.bdb", crash_j = dir / "crash.bdb-journal";
        std::vector<uint8_t> base, log;
        std::vector<size_t> ends;                 // journal size after each unit of work
        {
            Database db((dir / "live.bdb").string());
            const auto size_now = [&] { return size_t(fs::file_size(dir / "live.bdb-journal")); };
            db.execute("CREATE TABLE n (v INT64)");
            db.checkpoint();
            base = read_all(dir / "live.bdb");
            ends.push_back(size_now());
            for (int i = 1; i <= 4; ++i) { db.execute("INSERT INTO n VALUES (" + std::to_string(i) + ")"); ends.push_back(size_now()); }
            db.execute("BEGIN; INSERT INTO n VALUES (5); INSERT INTO n VALUES (6); COMMIT");
            ends.push_back(size_now());
            log = read_all(dir / "live.bdb-journal");
        }
        const std::string want[] = {"", "1", "1;2", "1;2;3", "1;2;3;4", "1;2;3;4;5;6"};
        const auto reopened = [&](const std::vector<uint8_t>& j) {
            write_all(crash, base);
            write_all(crash_j, j);
            Database db(crash.string());
            std::string s = show(db.execute("SELECT v FROM n"));
            db.execute("INSERT INTO n VALUES (100)");      // and it goes on working
            CHECK(show(db.execute("SELECT COUNT(*) FROM n WHERE v = 100")) == "1");
            return s;
        };
        for (size_t cut = 0; cut <= log.size(); ++cut) {
            size_t whole = 0;
            while (whole + 1 < ends.size() && ends[whole + 1] <= cut) ++whole;
            CHECK(reopened({log.begin(), log.begin() + std::ptrdiff_t(cut)}) == want[whole]);
        }
        for (size_t at = ends[0]; at < log.size(); ++at) {
            auto bad = log;
            bad[at] ^= 0x20;
            size_t whole = 0;
            while (ends[whole + 1] <= at) ++whole;
            CHECK(reopened(bad) == want[whole]);
        }
        // Crash between the new .bdb and the new journal: the old journal is not applied twice.
        write_all(crash, base);
        write_all(crash_j, log);
        { Database db(crash.string()); }
        write_all(crash_j, log);
        { Database db(crash.string()); CHECK(show(db.execute("SELECT v FROM n")) == want[5]); }
        // An older .bdb with a newer journal is refused, and both are kept.
        { Database db(crash.string()); db.execute("INSERT INTO n VALUES (7)"); log = read_all(crash_j); }
        write_all(crash, base);
        write_all(crash_j, log);
        CHECK_THROWS(Database(crash.string()), "newer copy");
        CHECK(read_all(crash_j) == log);
    }

    // Damage to the .bdb is reported, wherever it is; the file is left alone.
    {
        const fs::path bad = dir / "bad.bdb";
        const auto good = read_all(file);
        for (size_t at = 0; at < good.size(); at += 1 + good.size() / 400) {
            auto b = good;
            b[at] ^= 0x41;
            write_all(bad, b);
            CHECK_THROWS(Database(bad.string()), "");
            CHECK(read_all(bad) == b);
            // Cut right after the (here empty) media records, the file looks exactly
            // like one from before SQL sections. Saving never leaves such a file.
            if (at == 16) continue;
            write_all(bad, {good.begin(), good.begin() + std::ptrdiff_t(at)});
            CHECK_THROWS(Database(bad.string()), "");
        }
    }

    // A save that fails changes nothing, on disk or in memory.
    {
        const std::string f = (dir / "blocked.bdb").string();
        Database db(f);
        db.execute("CREATE TABLE t (v INT64); INSERT INTO t VALUES (1)");
        fs::create_directories(f + ".tmp/x");     // a folder in the way of the temporary file
        std::vector<uint8_t> px(12, 9);
        CHECK_THROWS(db.insert_media("p", igdc::MediaKind::Image2D, {2, 2, 1, 1, 3}, px), "Not saved");
        CHECK(show(db.execute("SELECT COUNT(*) FROM media")) == "0");
        CHECK(show(db.execute("SELECT v FROM t")) == "1");
        db.execute("INSERT INTO t VALUES (2)");
        fs::remove_all(f + ".tmp");
        CHECK(db.insert_media("p", igdc::MediaKind::Image2D, {2, 2, 1, 1, 3}, px) == 1);
        CHECK(show(db.execute("SELECT v FROM t")) == "1;2");
    }

    // Media records in the same file, seen from SQL.
    {
        const std::string f = (dir / "media.bdb").string();
        std::vector<uint8_t> img, vid(16 * 12 * 5 * 3), vol(6 * 6 * 6 * 2 * 4);
        for (char c : std::string("P6\n20 14\n255\n")) img.push_back(uint8_t(c));
        for (int i = 0; i < 20 * 14 * 3; ++i) img.push_back(uint8_t(i / 7 * (i % 3 + 1)));
        for (size_t i = 0; i < vid.size(); ++i) vid[i] = uint8_t(i / 5);
        for (size_t i = 0; i < vol.size(); ++i) vol[i] = uint8_t(i / 3);
        write_all(dir / "i.ppm", img);
        write_all(dir / "v.rgb", vid);
        write_all(dir / "s.raw", vol);
        {
            Database db(f);
            db.execute("CREATE TABLE notes (media_id INT64, note TEXT); INSERT INTO notes VALUES (1, 'castle'), (3, 'model')");
            CHECK(show(db.execute("IMPORT IMAGE " + quote(dir / "i.ppm") + " AS 'pic'")) == "1");
            db.execute("SET STORAGE LIVE; IMPORT IMAGE " + quote(dir / "i.ppm") + " AS 'pic copy'; SET STORAGE MAX");
            db.execute("IMPORT SCENE " + quote(dir / "s.raw") + " AS 'scene' SIZE (6, 6, 6, 2, 4)");
            db.execute("IMPORT VIDEO " + quote(dir / "v.rgb") + " AS 'clip' SIZE (16, 12, 5, 3)");
            CHECK_THROWS(db.execute("IMPORT VIDEO " + quote(dir / "v.rgb") + " AS 'clip' SIZE (16, 12, 6, 3)"), "does not match");
            CHECK_THROWS(db.execute("BEGIN; IMPORT IMAGE " + quote(dir / "i.ppm") + " AS 'x'"), "inside a transaction");
            db.execute("ROLLBACK");
        }
        Database db(f);
        CHECK(show(db.execute("SELECT id, label, kind, width, height, depth, frames, channels FROM media")) ==
              "1,pic,Image2D,20,14,1,1,3;2,pic copy,Image2D,20,14,1,1,3;3,scene,Scene4D,6,6,6,2,4;4,clip,Video2D,16,12,1,5,3");
        CHECK(show(db.execute("SELECT m.label, n.note FROM media m JOIN notes n ON n.media_id = m.id ORDER BY m.id")) == "pic,castle;scene,model");
        CHECK(show(db.execute("SELECT label, score FROM SIMILAR(1, 1)")) == "pic copy,1.0");
        db.execute("EXPORT MEDIA 2 TO " + quote(dir / "o.ppm") + "; EXPORT MEDIA 3 TO " + quote(dir / "o.raw") + "; EXPORT MEDIA 4 TO " + quote(dir / "o.rgb"));
        CHECK(read_all(dir / "o.ppm") == img);
        CHECK(read_all(dir / "o.raw") == vol);
        CHECK(read_all(dir / "o.rgb") == vid);
        db.execute("EXPORT MEDIA 4 TO " + quote(dir / "f3.rgb") + " CLIP (0, 16, 0, 12, 0, 1, 3, 4)");
        CHECK(read_all(dir / "f3.rgb") == std::vector<uint8_t>(vid.begin() + 3 * 576, vid.begin() + 4 * 576));
        CHECK_THROWS(db.execute("DELETE FROM media"), "cannot be changed this way");
        CHECK_THROWS(db.execute("CREATE TABLE media (x INT)"), "reserved");
        CHECK_THROWS(db.execute("DROP MEDIA 77"), "Unknown media id");
        db.execute("CREATE TABLE copy (id INT64, label TEXT); INSERT INTO copy SELECT id, label FROM media; DROP MEDIA 2");
        CHECK(show(db.execute("SELECT id FROM media")) == "1;3;4");
        db.set_file_access(false);
        CHECK_THROWS(db.execute("EXPORT MEDIA 1 TO " + quote(dir / "no.raw")), "switched off");
        CHECK_THROWS(db.execute("COPY copy TO " + quote(dir / "no.csv")), "switched off");
        db.close();
        Database again(f);
        CHECK(show(again.execute("SELECT COUNT(*) FROM copy")) == "4");
        CHECK_THROWS(db.execute("SELECT 1"), "closed");
    }

    // CSV out and in again.
    {
        Database db((dir / "csv.bdb").string());
        db.execute("CREATE TABLE a (id INT64, s TEXT, d DOUBLE, b BBOX); CREATE TABLE c (id INT64, s TEXT, d DOUBLE, b BBOX)");
        db.execute("INSERT INTO a VALUES (1, 'plain', 0.1, BBOX(0,0,0,1,1,1)), (2, 'a,\"b\"\nc', NULL, NULL), (3, '', -2, NULL), (NULL, NULL, 1e300, NULL)");
        db.execute("COPY a TO " + quote(dir / "a.csv") + " HEADER; COPY c FROM " + quote(dir / "a.csv") + " HEADER");
        CHECK(show(db.execute("SELECT * FROM a")) == show(db.execute("SELECT * FROM c")));
        CHECK(show(db.execute("SELECT COUNT(*) FROM c WHERE s IS NULL")) == "1");
        const std::string text = "s,id\r\nx,1\r\ny,oops\r\n";
        write_all(dir / "bad.csv", {text.begin(), text.end()});
        CHECK_THROWS(db.execute("COPY c FROM " + quote(dir / "bad.csv") + " HEADER"), "CSV record 3");
        CHECK(show(db.execute("SELECT COUNT(*) FROM c")) == "4");
    }

    // A file from before SQL tables and checksums still opens, and can take tables.
    {
        const fs::path old = dir / "old.bdb";
        fs::copy_file(data / "before_sections.bdb", old);
        {
            Database db(old.string());
            CHECK(show(db.execute("SELECT label, raw_bytes FROM media")) == "old image,324;old video,576;old scene,512");
            db.execute("CREATE TABLE t (x INT64)");
        }
        Database db(old.string());
        CHECK(show(db.execute("SHOW TABLES")) == "t,0,1");
        for (uint64_t id = 1; id <= 3; ++id) {
            const auto& d = db.media().find(id)->dims;
            const auto raw = db.media().extract_clip_raw(id, {0, d.width, 0, d.height, 0, d.depth, 0, d.frames});
            const size_t k = id == 1 ? 3 : id == 2 ? 5 : 7;
            bool same = true;
            for (size_t i = 0; i < raw.size(); ++i) same = same && raw[i] == uint8_t(i * k + (i >> 4));
            CHECK(same);
        }
        // The media class on its own keeps sections it does not know.
        db.close();
        igdc::MultimodalDB m;
        m.load_db(old.string());
        m.save_db(old.string());
        CHECK(show(Database(old.string()).execute("SHOW TABLES")) == "t,0,1");
    }

    fs::remove_all(dir);
    return report("Database file");
}
