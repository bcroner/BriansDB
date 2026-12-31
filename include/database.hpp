#pragma once
// A BriansDB database file: SQL tables and media records together in one .bdb.
//
//     briansdb::Database db("shop.bdb");          // opened, or created
//     db.execute("CREATE TABLE t (id INT64 PRIMARY KEY, name TEXT)");
//     db.execute("INSERT INTO t VALUES (1, 'Ann')");
//
// Durability. The .bdb holds the last checkpoint. Each statement outside a
// transaction, and each COMMIT, is appended to "<file>-journal" and flushed to
// the disk before execute() returns. Opening the database reads the .bdb and
// repeats the journal, so a crash loses nothing that was reported as done, and
// an unfinished transaction leaves no trace. A checkpoint (on close, on
// CHECKPOINT, after media changes, and when the journal passes 64 MiB) writes
// a new .bdb that replaces the old one in a single step.
//
// One process may have a database open at a time, and one thread may use a
// Database object at a time.
//
// Files. SQL tables are section "SQLT" of the .bdb (media_db.hpp):
//     uint8 version 1 | uint64 generation | uint32 count | per table: uint64 size, bytes (sql_table.hpp)
// Journal: "BDBJ" | uint32 version 1 | uint64 generation, then per record:
//     uint32 size | uint32 CRC-32 of generation and data | data: uint32 count, per statement uint32 size, text
// The generation goes up with every checkpoint. A journal of an earlier
// generation is already contained in the .bdb and is dropped.

#include "file_io.hpp"
#include "media_db.hpp"
#include "sql_engine.hpp"
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace briansdb {

class Database {
public:
    using QueryResult = sql::QueryResult;

    explicit Database(std::string path) : path_(std::move(path)), journal_path_(path_ + "-journal"), lock_(path_) {
        engine_.set_table_source([this](const std::string& n, const std::vector<sql::CellValue>& a) { return media_table(n, a); },
                                 {"media", "similar"});
        load();
    }
    Database(const Database&) = delete;
    Database& operator=(const Database&) = delete;

    // Saves what the journal holds. If that fails the journal still has it all.
    ~Database() {
        try { close(); } catch (...) {}
    }

    // Rolls back an open transaction, writes a checkpoint if anything changed, and releases the file.
    void close() {
        if (!open_) return;
        if (engine_.in_transaction()) rollback();
        if (!broken_ && journal_records_ > 0) checkpoint();
        open_ = false;
        journal_.close();
        std::error_code ec;
        if (!broken_) std::filesystem::remove(journal_path_, ec);
        lock_.release();
    }

    // Runs one or more statements separated by ';' and returns the last result.
    // Statements before a failing one keep their effect; the failing one has none.
    QueryResult execute(std::string_view sql_text) {
        QueryResult last;
        for (const sql::Statement& st : sql::Parser::parse(sql_text)) last = execute(st);
        return last;
    }

    QueryResult execute(const sql::Statement& st) {
        using K = sql::Statement::Kind;
        if (!open_) throw sql::SqlError("The database is closed");
        if (broken_) throw sql::SqlError("The database file could not be written; reopen it to continue from the last saved state");
        switch (st.kind) {
            case K::Select: case K::ShowTables: case K::Describe: case K::CopyTo: return engine_.execute(st);
            case K::Begin:
                pending_.clear();
                pending_outside_ = false;
                return engine_.execute(st);
            case K::Rollback: {
                QueryResult r = engine_.execute(st);
                pending_.clear();
                return r;
            }
            case K::Commit: {
                QueryResult r = engine_.execute(st);
                const std::vector<std::string> done = std::move(pending_);
                pending_.clear();
                if (!done.empty()) save(done, pending_outside_);
                return r;
            }
            case K::Checkpoint: no_transaction("CHECKPOINT"); guarded([&] { checkpoint(); }); return message("CHECKPOINT");
            case K::Import: return import_media(st);
            case K::Export: return export_media(st);
            case K::DropMedia: {
                no_transaction("DROP MEDIA");
                if (!media_.remove(st.id)) throw sql::SqlError("Unknown media id: " + std::to_string(st.id));
                guarded([&] { checkpoint(); });
                return message("DROPPED MEDIA " + std::to_string(st.id));
            }
            case K::SetStorage:
                media_.set_storage_mode(st.word == "MAX" ? igdc::StorageMode::Max : st.word == "LIVE" ? igdc::StorageMode::Live
                                                                                                     : igdc::StorageMode::Standard);
                return message("STORAGE " + st.word);
            default: break;
        }
        QueryResult r = engine_.execute(st);
        if (engine_.in_transaction()) {
            pending_.push_back(st.text);
            pending_outside_ = pending_outside_ || engine_.used_outside_data();
        } else {
            save({st.text}, engine_.used_outside_data());
        }
        return r;
    }

    // Writes everything into the .bdb and empties the journal.
    void checkpoint() {
        if (engine_.in_transaction()) throw sql::SqlError("CHECKPOINT is not allowed inside a transaction");
        sql::storage::Writer w;
        w.u8(1);
        w.u64(generation_ + 1);
        w.u32(static_cast<uint32_t>(engine_.tables().size()));
        for (const auto& [key, t] : engine_.tables()) w.blob(t->compress_columnar_igdc());
        media_.sections()["SQLT"] = std::move(w.bytes);
        media_.save_db(path_);
        media_.sections().erase("SQLT");
        ++generation_;
        start_journal();
    }

    // Adds a media record from memory; returns its id.
    uint64_t insert_media(std::string label, igdc::MediaKind kind, igdc::Dimensions4D dims, std::span<const uint8_t> raw) {
        no_transaction("Adding media");
        const uint64_t id = media_.insert(std::move(label), kind, dims, raw);
        guarded([&] { checkpoint(); });
        return id;
    }

    [[nodiscard]] const igdc::MultimodalDB& media() const { return media_; }
    [[nodiscard]] const sql::BriansSqlEngine& engine() const { return engine_; }
    [[nodiscard]] const std::string& path() const { return path_; }
    // Statements repeated from the journal when the database was opened.
    [[nodiscard]] size_t recovered_statements() const { return recovered_; }
    // Switches off IMPORT, EXPORT and COPY, for SQL text that is not trusted.
    void set_file_access(bool on) { engine_.set_file_access(on); }

private:
    static constexpr uint64_t kJournalLimit = uint64_t(64) << 20;
    static constexpr size_t kJournalHeader = 16;

    std::string path_, journal_path_;
    igdc::file_io::FileLock lock_;
    igdc::MultimodalDB media_;
    sql::BriansSqlEngine engine_;
    uint64_t generation_ = 0, journal_bytes_ = 0, journal_records_ = 0;
    std::ofstream journal_;
    std::vector<std::string> pending_;            // statements of the open transaction
    bool pending_outside_ = false, open_ = true, broken_ = false;
    size_t recovered_ = 0;

    static QueryResult message(std::string m) {
        QueryResult r;
        r.status_message = std::move(m);
        return r;
    }

    void no_transaction(const std::string& what) const {
        if (engine_.in_transaction()) throw sql::SqlError(what + " is not allowed inside a transaction");
    }
    void rollback() {
        engine_.execute("ROLLBACK");
        pending_.clear();
    }

    // Runs a step that writes files. If it fails, memory goes back to what the
    // files hold, so that nothing is shown as saved that is not.
    template <typename F>
    void guarded(F step) {
        try {
            step();
        } catch (const std::exception& e) {
            const std::string why = e.what();
            try { load(); } catch (...) { broken_ = true; }
            throw sql::SqlError("Not saved: " + why);
        }
    }

    void save(const std::vector<std::string>& statements, bool outside) {
        guarded([&] {
            // A statement that read a file or a media record cannot be repeated
            // from its text later, so its result goes into the .bdb now.
            if (outside) { checkpoint(); return; }
            append_journal(statements);
            if (journal_bytes_ > kJournalLimit) checkpoint();
        });
    }

    // ---------------- journal ----------------

    static uint32_t record_crc(uint64_t generation, std::span<const uint8_t> data) {
        sql::storage::Writer g;
        g.u64(generation);
        return igdc::file_io::crc32(data.data(), data.size(), igdc::file_io::crc32(g.bytes.data(), g.bytes.size()));
    }

    void write_journal(const std::vector<uint8_t>& bytes) {
        journal_.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        journal_.flush();
        if (!journal_) throw std::runtime_error("cannot write " + journal_path_);
        igdc::file_io::sync_file(journal_path_);
        journal_bytes_ += bytes.size();
    }

    void start_journal() {
        journal_.close();
        journal_.clear();
        journal_.open(journal_path_, std::ios::binary | std::ios::trunc);
        if (!journal_) throw std::runtime_error("cannot write " + journal_path_);
        journal_bytes_ = journal_records_ = 0;
        sql::storage::Writer w;
        for (char c : {'B', 'D', 'B', 'J'}) w.u8(static_cast<uint8_t>(c));
        w.u32(1);
        w.u64(generation_);
        write_journal(w.bytes);
        igdc::file_io::sync_parent(journal_path_);
    }

    void append_journal(const std::vector<std::string>& statements) {
        sql::storage::Writer data;
        data.u32(static_cast<uint32_t>(statements.size()));
        for (const auto& s : statements) data.str(s);
        if (data.bytes.size() > kJournalLimit) { checkpoint(); return; }
        sql::storage::Writer w;
        w.u32(static_cast<uint32_t>(data.bytes.size()));
        w.u32(record_crc(generation_, data.bytes));
        w.bytes.insert(w.bytes.end(), data.bytes.begin(), data.bytes.end());
        write_journal(w.bytes);
        ++journal_records_;
    }

    // ---------------- opening ----------------

    void load() {
        journal_.close();
        journal_.clear();
        pending_.clear();
        recovered_ = 0;
        const igdc::StorageMode mode = media_.storage_mode();
        igdc::MultimodalDB fresh;
        fresh.set_storage_mode(mode);
        sql::BriansSqlEngine::Tables tables;
        generation_ = 0;
        const bool exists = std::filesystem::exists(path_);
        if (exists) {
            fresh.load_db(path_);
            const auto it = fresh.sections().find("SQLT");
            if (it != fresh.sections().end()) {
                sql::storage::Reader r(it->second);
                if (r.u8() != 1) throw std::runtime_error("This database was written by a newer version of BriansDB");
                generation_ = r.u64();
                const uint32_t n = r.u32();
                for (uint32_t i = 0; i < n; ++i) {
                    auto t = std::make_shared<sql::Table>(sql::Table::from_columnar_igdc(r.blob()));
                    const std::string key = sql::to_lower(t->name);
                    if (!tables.emplace(key, std::move(t)).second) throw std::runtime_error("Damaged SQL table data: table twice");
                }
                fresh.sections().erase("SQLT");
            }
        }
        media_ = std::move(fresh);
        engine_.set_tables(std::move(tables));
        replay();
        if (!exists) checkpoint();                // a new database exists on disk from the start
    }

    void replay() {
        std::vector<uint8_t> all;
        {
            std::ifstream in(journal_path_, std::ios::binary);
            if (in) all.assign(std::istreambuf_iterator<char>(in), {});
        }
        uint64_t keep = 0, records = 0;
        if (all.size() >= kJournalHeader) {
            sql::storage::Reader r(all);
            const auto magic = r.take(4);
            if (std::memcmp(magic.data(), "BDBJ", 4) != 0) throw std::runtime_error("Not a BriansDB journal: " + journal_path_);
            if (r.u32() != 1) throw std::runtime_error("The journal was written by a newer version of BriansDB");
            const uint64_t g = r.u64();
            if (g > generation_)
                throw std::runtime_error("The journal belongs to a newer copy of this database (was an older .bdb put back?). "
                                         "To open the .bdb without it, move this file away: " + journal_path_);
            if (g == generation_) {
                keep = kJournalHeader;
                // Stop at the first record that is cut short or fails its checksum:
                // it was being written when the machine stopped, and execute() had
                // not returned for it.
                while (all.size() - keep >= 8) {
                    sql::storage::Reader rec(std::span<const uint8_t>(all).subspan(keep));
                    const uint32_t size = rec.u32(), crc = rec.u32();
                    if (size > all.size() - keep - 8) break;
                    const auto data = rec.take(size);
                    if (record_crc(g, data) != crc) break;
                    sql::storage::Reader d(data);
                    const uint32_t n = d.u32();
                    for (uint32_t i = 0; i < n; ++i, ++recovered_) engine_.execute(d.str());
                    keep += 8 + uint64_t(size);
                    ++records;
                }
            }
        }
        if (keep == 0) {
            start_journal();
            return;
        }
        if (keep < all.size()) std::filesystem::resize_file(journal_path_, keep);
        journal_.open(journal_path_, std::ios::binary | std::ios::app);
        if (!journal_) throw std::runtime_error("cannot write " + journal_path_);
        journal_bytes_ = keep;
        journal_records_ = records;
    }

    // ---------------- media ----------------

    static const char* kind_name(igdc::MediaKind k) {
        switch (k) {
            case igdc::MediaKind::Image2D: return "Image2D";
            case igdc::MediaKind::Video2D: return "Video2D";
            case igdc::MediaKind::Scene3D: return "Scene3D";
            case igdc::MediaKind::Scene4D: return "Scene4D";
        }
        return "?";
    }

    // media: one row per record. SIMILAR(id [, count]): the records most like it, best first.
    std::shared_ptr<const sql::Table> media_table(const std::string& name, const std::vector<sql::CellValue>& args) const {
        using sql::ColType;
        auto t = std::make_shared<sql::Table>();
        t->name = name;
        const auto column = [&](const char* n, ColType type) { t->columns.push_back({n, type, true, false, {}}); };
        column("id", ColType::Int64);
        column("label", ColType::Text);
        column("kind", ColType::Text);
        if (name == "media") {
            if (!args.empty()) throw sql::SqlError("media takes no arguments");
            for (const char* n : {"width", "height", "depth", "frames", "channels", "raw_bytes", "stored_bytes"}) column(n, ColType::Int64);
            for (size_t i = 0; i < media_.size(); ++i) {
                const igdc::MediaRecord& r = media_.get_record(i);
                const auto& d = r.dims;
                uint64_t stored = r.lossless_video_gop.size();
                for (const auto& b : r.bit_tables) stored += b.export_table_igdc().size();
                t->rows.push_back({int64_t(r.id), r.label, std::string(kind_name(r.kind)), int64_t(d.width), int64_t(d.height), int64_t(d.depth),
                                   int64_t(d.frames), int64_t(d.channels),
                                   int64_t(uint64_t(d.width) * d.height * d.depth * d.frames * d.channels), int64_t(stored)});
            }
            return t;
        }
        column("frame", ColType::Int64);
        column("score", ColType::Double);
        const auto whole = [&](size_t i) -> int64_t {
            if (const auto* v = std::get_if<int64_t>(&args[i]); v && *v >= 0) return *v;
            throw sql::SqlError("SIMILAR takes a media id and, if wanted, how many to return");
        };
        if (args.empty() || args.size() > 2) throw sql::SqlError("SIMILAR takes a media id and, if wanted, how many to return");
        const auto id = static_cast<uint64_t>(whole(0));
        const auto count = args.size() == 2 ? static_cast<size_t>(whole(1)) : size_t(10);
        const igdc::MediaRecord* q = media_.find(id);
        if (!q) throw sql::SqlError("Unknown media id: " + std::to_string(id));
        const bool flat = q->kind == igdc::MediaKind::Image2D || q->kind == igdc::MediaKind::Video2D;
        const auto hits = flat ? media_.search_2d(q->index_2d, false, SIZE_MAX) : media_.search_3d4d(q->index_3d4d, SIZE_MAX);
        for (const auto& h : hits) {
            if (t->rows.size() >= count) break;
            if (h.id == id) continue;
            t->rows.push_back({int64_t(h.id), h.label, std::string(kind_name(h.kind)), int64_t(h.matched_frame_offset), h.score});
        }
        return t;
    }

    static std::vector<uint8_t> read_file(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw sql::SqlError("Cannot read file: " + path);
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), {});
        if (in.bad()) throw sql::SqlError("Cannot read file: " + path);
        return bytes;
    }
    void need_files() const {
        if (!engine_.file_access()) throw sql::SqlError("File access is switched off");
    }

    QueryResult import_media(const sql::Statement& st) {
        no_transaction("IMPORT");
        need_files();
        const std::vector<uint8_t> file = read_file(st.path);
        std::span<const uint8_t> raw(file);
        igdc::Dimensions4D d;
        igdc::MediaKind kind = igdc::MediaKind::Image2D;
        const auto& n = st.numbers;
        if (st.word == "IMAGE") {
            const igdc::image::PnmInfo info = igdc::image::parse_pnm(raw);
            if (!info.ok) throw sql::SqlError("Not an 8-bit PGM (P5) or PPM (P6) image: " + st.path);
            d = {info.width, info.height, 1, 1, info.channels};
            raw = raw.subspan(info.header_len);
        } else if (st.word == "VIDEO") {
            kind = igdc::MediaKind::Video2D;
            d = {n[0], n[1], 1, n[2], n[3]};
        } else {
            kind = n[3] > 1 ? igdc::MediaKind::Scene4D : igdc::MediaKind::Scene3D;
            d = {n[0], n[1], n[2], n[3], n[4]};
        }
        const long double want = static_cast<long double>(d.width) * d.height * d.depth * d.frames * d.channels;
        if (want != static_cast<long double>(raw.size()))
            throw sql::SqlError(st.path + " has " + std::to_string(raw.size()) + " bytes of samples, which does not match the given size");
        const uint64_t id = insert_media(st.name, kind, d, raw);
        QueryResult r = message("IMPORTED MEDIA " + std::to_string(id));
        r.headers = {"id"};
        r.rows = {{int64_t(id)}};
        return r;
    }

    // Raw samples, or a PGM/PPM file when the name ends in .pgm or .ppm and the clip is one 8-bit picture.
    QueryResult export_media(const sql::Statement& st) {
        need_files();
        const igdc::MediaRecord* rec = media_.find(st.id);
        if (!rec) throw sql::SqlError("Unknown media id: " + std::to_string(st.id));
        const auto& d = rec->dims;
        igdc::ClipBox4D box{0, d.width, 0, d.height, 0, d.depth, 0, d.frames};
        if (!st.numbers.empty()) {
            const auto& n = st.numbers;
            box = {n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7]};
        }
        const std::string ext = sql::to_lower(std::filesystem::path(st.path).extension().string());
        const uint32_t w = box.x1 - box.x0, h = box.y1 - box.y0;
        std::string header;
        if (ext == ".ppm" || ext == ".pgm") {
            if (d.channels != (ext == ".ppm" ? 3U : 1U) || box.z1 - box.z0 != 1 || box.t1 - box.t0 != 1)
                throw sql::SqlError(ext + " needs one picture with " + (ext == ".ppm" ? "3 channels" : "1 channel"));
            header = std::string(ext == ".ppm" ? "P6" : "P5") + "\n" + std::to_string(w) + " " + std::to_string(h) + "\n255\n";
        }
        const std::vector<uint8_t> clip = media_.extract_clip_raw(st.id, box);
        std::ofstream out(st.path, std::ios::binary | std::ios::trunc);
        out << header;
        out.write(reinterpret_cast<const char*>(clip.data()), static_cast<std::streamsize>(clip.size()));
        out.close();
        if (!out) throw sql::SqlError("Cannot write file: " + st.path);
        return message("EXPORTED MEDIA " + std::to_string(st.id) + " (" + std::to_string(clip.size()) + " BYTES) TO " + st.path);
    }
};

} // namespace briansdb
