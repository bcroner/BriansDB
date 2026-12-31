// Runs one SQL statement per input line and prints "OK" or "ERR <message>",
// the result as CSV, and a line with a single "."; used by sql_vs_sqlite.py.
#include "sql_engine.hpp"
#include <iostream>
#include <string>

int main() {
    briansdb::sql::BriansSqlEngine db;
    std::string line;
    while (std::getline(std::cin, line)) {
        try {
            const auto r = db.execute(line);
            std::cout << "OK\n" << (r.headers.empty() ? "" : db.csv_text(r, false));
        } catch (const std::exception& e) {
            std::cout << "ERR " << e.what() << "\n";
        }
        std::cout << ".\n" << std::flush;
    }
}
