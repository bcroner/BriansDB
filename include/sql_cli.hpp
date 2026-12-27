#pragma once
#include "sql_engine.hpp"
#include <iostream>
#include <string>
#include <string_view>

namespace briansdb::sql {

inline void print_cell(const CellValue& cell) {
    if (std::holds_alternative<int64_t>(cell)) {
        std::cout << std::get<int64_t>(cell);
    } else if (std::holds_alternative<double>(cell)) {
        std::cout << std::get<double>(cell);
    } else if (std::holds_alternative<std::string>(cell)) {
        std::cout << std::get<std::string>(cell);
    } else if (std::holds_alternative<BBox3D>(cell)) {
        const auto& b = std::get<BBox3D>(cell);
        std::cout << "BBOX(" << b.min_x << "," << b.min_y << "," << b.min_z
                  << "," << b.max_x << "," << b.max_y << "," << b.max_z << ")";
    }
}

inline void print_result(const QueryResult& res) {
    if (!res.headers.empty()) {
        for (size_t i = 0; i < res.headers.size(); ++i) {
            if (i > 0) std::cout << " | ";
            std::cout << res.headers[i];
        }
        std::cout << "\n----------------------------------------\n";
        for (const auto& row : res.rows) {
            for (size_t i = 0; i < row.size(); ++i) {
                if (i > 0) std::cout << " | ";
                print_cell(row[i]);
            }
            std::cout << "\n";
        }
    }
    if (!res.status_message.empty()) {
        std::cout << res.status_message << "\n";
    }
}

inline int run_sql_cli(int argc, char** argv) {
    BriansSqlEngine db;
    // Pre-populate sample multimodal catalog table for immediate querying
    db.execute("CREATE TABLE media_catalog (id INT64, title TEXT, modality TEXT, bbox BBOX3D);");
    db.execute("INSERT INTO media_catalog VALUES (1, 'OrbitalStation', 'Scene3D', BBOX(-2.0, -2.0, -2.0, 2.0, 2.0, 2.0));");

    // One-shot mode: ./igdc sql "SELECT * FROM media_catalog;"
    if (argc >= 3) {
        try {
            print_result(db.execute(argv[2]));
            return 0;
        } catch (const std::exception& ex) {
            std::cerr << "[SQL ERROR] " << ex.what() << "\n";
            return 1;
        }
    }

    std::cout << "BriansDB SQL Engine (IGDC Columnar + Spatial BBox3D). Type 'EXIT' to quit.\n";
    std::string line;
    while (true) {
        std::cout << "briansdb> " << std::flush;
        if (!std::getline(std::cin, line)) break;
        if (line == "EXIT" || line == "exit" || line == "\\q") break;
        if (line.empty()) continue;
        try {
            print_result(db.execute(line));
        } catch (const std::exception& ex) {
            std::cerr << "[SQL ERROR] " << ex.what() << "\n";
        }
    }
    return 0;
}

} // namespace briansdb::sql
