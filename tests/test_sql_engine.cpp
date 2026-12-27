#include "sql_engine.hpp"
#include <cassert>
#include <iostream>

int main() {
    using namespace briansdb::sql;
    BriansSqlEngine db;
    db.execute("CREATE TABLE assets (id INT64, title TEXT, modality TEXT, vertices INT64, bbox BBOX3D);");
    db.execute("INSERT INTO assets VALUES (1, 'OrbitalStation', 'Scene3D', 12400, BBOX(-2.0, -2.0, -2.0, 2.0, 2.0, 2.0));");
    db.execute("INSERT INTO assets VALUES (2, 'DistantNebula', 'Scene3D', 8200, BBOX(50.0, 50.0, 50.0, 90.0, 90.0, 90.0));");
    db.execute("INSERT INTO assets VALUES (3, 'CyberHarbor', 'Scene4D', 34000, BBOX(-1.0, -1.0, -1.0, 1.5, 1.5, 1.5));");

    auto r1 = db.execute("SELECT id, title FROM assets WHERE vertices > 10000;");
    assert(r1.rows.size() == 2);
    assert(std::get<std::string>(r1.rows[0][1]) == "OrbitalStation");
    assert(std::get<std::string>(r1.rows[1][1]) == "CyberHarbor");

    auto r2 = db.execute("SELECT title FROM assets WHERE WITHIN_BBOX(bbox, -1.5, -1.5, -1.5, 1.5, 1.5, 1.5);");
    assert(r2.rows.size() == 2);

    auto compressed = db.get_table("assets").compress_columnar_igdc();
    assert(!compressed.empty());
    std::cout << "[PASS] BriansDB SQL Engine: CREATE, INSERT, SELECT, WHERE, WITHIN_BBOX & IGDC columnar compression verified.\n";
    return 0;
}
