#pragma once
// igdc sql: a shell for .bdb databases.

#include "database.hpp"
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

namespace briansdb::sql {

inline void print_result(const QueryResult& res, bool csv = false) {
    if (csv) {
        if (!res.headers.empty()) std::cout << BriansSqlEngine::csv_text(res, true);
        return;
    }
    if (!res.headers.empty()) {
        for (size_t i = 0; i < res.headers.size(); ++i) std::cout << (i ? " | " : "") << res.headers[i];
        std::cout << "\n----------------------------------------\n";
        for (const auto& row : res.rows) {
            for (size_t i = 0; i < row.size(); ++i) std::cout << (i ? " | " : "") << value_text(row[i]);
            std::cout << "\n";
        }
    }
    if (!res.status_message.empty()) std::cout << res.status_message << "\n";
}

inline const char* sql_usage() {
    return "  igdc sql <file.bdb> [--csv] [\"<statements>\"]   run SQL, or open a shell; creates the file if needed\n"
           "  igdc sql [\"<statements>\"]                      the same in memory, with a small sample table\n";
}

// Shared by the file and in-memory shells. Reading from a pipe, the first error
// ends the run with status 1; at a terminal, the shell carries on.
template <typename Db>
int sql_shell(Db& db, const std::string& one_shot, bool have_one_shot, bool csv) {
    const auto run = [&](const std::string& text) {
        try {
            for (const Statement& st : Parser::parse(text)) print_result(db.execute(st), csv);
            std::cout.flush();
            return true;
        } catch (const std::exception& ex) {
            std::cout.flush();
            std::cerr << "[SQL ERROR] " << ex.what() << "\n";
            return false;
        }
    };
    if (have_one_shot) return run(one_shot) ? 0 : 1;

#ifdef _WIN32
    const bool tty = _isatty(_fileno(stdin)) != 0;
#else
    const bool tty = ::isatty(STDIN_FILENO) != 0;
#endif
    if (tty) std::cout << "BriansDB SQL. End statements with ';'. Type EXIT to quit.\n";
    std::string text, line;
    const auto blank = [](const std::string& s) { return s.find_first_not_of(" \t\r\n") == std::string::npos; };
    while (true) {
        if (tty) std::cout << (text.empty() ? "briansdb> " : "     ...> ") << std::flush;
        if (!std::getline(std::cin, line)) break;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (text.empty()) {
            const std::string word = to_upper(line);
            if (word == "EXIT" || word == "EXIT;" || word == "QUIT" || word == "\\Q") return 0;
            if (blank(line)) continue;
        }
        text += line + "\n";
        if (!statement_complete(text)) continue;
        if (!run(text) && !tty) return 1;
        text.clear();
    }
    if (tty) std::cout << "\n";
    return blank(text) || run(text) || tty ? 0 : 1;
}

inline int run_sql_cli(int argc, char** argv) {
    try {
        std::string file, sql_text;
        bool have_sql = false, csv = false;
        for (int a = 2; a < argc; ++a) {
            const std::string arg = argv[a];
            if (arg == "--csv") csv = true;
            else if (file.empty() && !have_sql && !arg.empty() && arg.find_first_of(" ;\n") == std::string::npos) file = arg;
            else if (file.empty() && !have_sql && arg.size() > 4 && to_lower(arg.substr(arg.size() - 4)) == ".bdb") file = arg;
            else if (!have_sql) { sql_text = arg; have_sql = true; }
            else {
                std::cerr << "Usage:\n" << sql_usage();
                return 1;
            }
        }
        if (!file.empty()) {
            Database db(file);
            if (db.recovered_statements() > 0)
                std::cerr << "Recovered " << db.recovered_statements() << " statement(s) from the journal.\n";
            int rc = sql_shell(db, sql_text, have_sql, csv);
            if (db.engine().in_transaction()) {
                std::cerr << "[SQL ERROR] The open transaction was not committed; its changes are discarded.\n";
                rc = 1;
            }
            db.close();
            return rc;
        }
        BriansSqlEngine db;
        db.execute("CREATE TABLE media_catalog (id INT64, title TEXT, modality TEXT, bbox BBOX3D);"
                   "INSERT INTO media_catalog VALUES (1, 'OrbitalStation', 'Scene3D', BBOX(-2.0, -2.0, -2.0, 2.0, 2.0, 2.0));");
        return sql_shell(db, sql_text, have_sql, csv);
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}

} // namespace briansdb::sql
