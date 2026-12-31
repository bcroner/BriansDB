# SQL in BriansDB

A `.bdb` file holds SQL tables and media records (images, video, 3D and 4D
scenes) together.

```bash
igdc sql shop.bdb                               # shell; creates the file if needed
igdc sql shop.bdb "SELECT * FROM t"             # one run
igdc sql shop.bdb --csv "SELECT * FROM t"       # CSV with a header line
igdc sql shop.bdb < script.sql                  # stops at the first error, exit status 1
```

From C++:

```cpp
#include "database.hpp"
briansdb::Database db("shop.bdb");
db.execute("CREATE TABLE t (id INT64 PRIMARY KEY, name TEXT)");
db.execute("INSERT INTO t VALUES (1, 'Ann')");
for (const auto& row : db.execute("SELECT name FROM t").rows)
    std::cout << std::get<std::string>(row[0]) << "\n";
```

## Types

| type | other names | values |
|---|---|---|
| `INT64` | `INT`, `INTEGER`, `BIGINT`, `SMALLINT`, `BOOLEAN` | 64-bit whole numbers; `TRUE` is 1, `FALSE` is 0 |
| `DOUBLE` | `FLOAT`, `REAL` | 64-bit floating point |
| `TEXT` | `VARCHAR(n)`, `CHAR(n)`, `STRING` | UTF-8 text; a length is accepted and not enforced |
| `BBOX3D` | `BBOX` | `BBOX(min_x, min_y, min_z, max_x, max_y, max_z)` |

Types are strict: a column refuses a value of another type instead of
converting it (a whole-number `DOUBLE` does fit in an `INT64` column, and any
`INT64` in a `DOUBLE` column). Comparing text with a number is an error. Use
`CAST(x AS type)` to convert. Integer overflow and division by zero are errors.

Table and column names match in any letter case. Put a name in double quotes to
use a reserved word or spaces. Text goes in single quotes, with `''` for a
quote inside it.

## Statements

```sql
CREATE TABLE [IF NOT EXISTS] t (
    id INT64 PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    price DOUBLE DEFAULT 1.5,
    code TEXT UNIQUE,
    box BBOX,
    UNIQUE (name, price)            -- also PRIMARY KEY (a, b)
);
DROP TABLE [IF EXISTS] t;
ALTER TABLE t ADD COLUMN c INT64 NOT NULL DEFAULT 0;
ALTER TABLE t DROP COLUMN c;
ALTER TABLE t RENAME COLUMN a TO b;
ALTER TABLE t RENAME TO u;

CREATE [UNIQUE] INDEX [IF NOT EXISTS] i ON t (a, b);
CREATE INDEX i ON t (box);          -- on a BBOX column: a spatial index (packed R-tree)
DROP INDEX [IF EXISTS] i;

INSERT INTO t [(columns)] VALUES (...), (...);
INSERT INTO t [(columns)] SELECT ...;
UPDATE t SET a = a + 1, b = 'x' [WHERE ...];
DELETE FROM t [WHERE ...];

BEGIN;  COMMIT;  ROLLBACK;
SHOW TABLES;  DESCRIBE t;  CHECKPOINT;

COPY t FROM 'file.csv' [HEADER];
COPY t TO 'file.csv' [HEADER];
COPY (SELECT ...) TO 'file.csv' [HEADER];
```

```sql
SELECT [DISTINCT] expressions [AS name], t.*, *
FROM t [alias] | (SELECT ...) alias
     [JOIN | LEFT JOIN | CROSS JOIN u ON ...] ...
[WHERE ...] [GROUP BY ...] [HAVING ...]
[ORDER BY expression | output name | output number [DESC], ...]
[LIMIT n] [OFFSET n]
```

Expressions: `+ - * / %`, `||`, `= != <> < <= > >=`, `AND OR NOT`,
`IS [NOT] NULL`, `[NOT] IN (list or SELECT)`, `[NOT] BETWEEN`, `[NOT] LIKE`
(`%`, `_`; ASCII letters match in either case), `CASE`, `CAST`, `EXISTS (SELECT)`,
and `(SELECT ...)` as a value.

Functions: `COUNT SUM AVG MIN MAX` (also with `DISTINCT`), `ABS ROUND FLOOR CEIL
SQRT`, `LENGTH UPPER LOWER TRIM SUBSTR`, `COALESCE NULLIF`, `BBOX`,
`WITHIN_BBOX(box, x0, y0, z0, x1, y1, z1)` and `BBOX_INTERSECTS(a, b)` (the boxes
touch or overlap), `BBOX_CONTAINS(a, b)` (b lies inside a), `BBOX_VOLUME`.

Rules worth knowing:

- NULLs sort first, and a `UNIQUE` column may hold several.
- Unique keys are checked on the finished result of a statement, so
  `UPDATE t SET id = id + 1` works.
- Each statement takes effect completely or not at all. An error inside a
  transaction undoes that statement only; the transaction stays open.

Not supported: `UNION`, `RIGHT` and `FULL` joins, subqueries that refer to the
outer query, window functions, views, triggers, foreign keys, `CHECK`.

## Media in SQL

```sql
IMPORT IMAGE 'castle.ppm' AS 'castle';                          -- 8-bit PGM or PPM
IMPORT VIDEO 'parade.rgb' AS 'parade' SIZE (640, 360, 120, 3);  -- width, height, frames, channels
IMPORT SCENE 'ride.raw' AS 'ride' SIZE (64, 64, 64, 10, 4);     -- width, height, depth, frames, channels
EXPORT MEDIA 1 TO 'out.ppm';                                    -- .ppm, .pgm, or raw samples
EXPORT MEDIA 2 TO 'clip.rgb' CLIP (0, 320, 0, 180, 0, 1, 30, 60);  -- x0, x1, y0, y1, z0, z1, t0, t1
DROP MEDIA 3;
SET STORAGE MAX;                                                -- or LIVE, STANDARD, for new records
```

Samples are 8-bit, interleaved, frame after frame. For any video or picture:

```bash
ffmpeg -i parade.mp4 -f rawvideo -pix_fmt rgb24 parade.rgb
ffmpeg -i castle.jpg castle.ppm
```

`media` is a read-only table of the records, and `SIMILAR(id [, count])` returns
the records whose shapes are most like those of record `id` (images and RGB video
against each other, RGBA scenes against each other), best first. Both work
anywhere a table does:

```sql
SELECT m.label, n.note, s.score
FROM SIMILAR(1, 5) s
JOIN media m ON m.id = s.id
LEFT JOIN notes n ON n.media_id = m.id
ORDER BY s.score DESC;
```

## Storage and safety

- After every statement (or `COMMIT`) the change is in `<file>-journal` and
  flushed to the disk before the program goes on. Opening the file after a crash
  or power cut brings back every finished statement and nothing of an
  unfinished transaction.
- `CHECKPOINT`, closing, media changes and a journal over 64 MiB fold the journal
  into the `.bdb`. The new file replaces the old one in one step and carries a
  checksum. Keep the `-journal` file with its `.bdb` until the database is closed.
- One process at a time can have a file open; others get an error.
- Columns are stored compressed with IGDC in chunks of 65,536 rows. After a
  change only the affected chunks are compressed again.
- `.bdb` files from before SQL tables still open. Older versions of BriansDB can
  read the media in new files, but saving from them drops the SQL tables.

Limits:

- All tables and records are held in memory while a database is open, and opening
  decompresses all of them. 500,000 rows of five columns (19.6 MB of CSV, 5.6 MB
  stored) take about 12 CPU-seconds, divided among the processor's cores.
- Each statement outside a transaction waits for the disk. For many inserts, use
  `BEGIN` ... `COMMIT` or `COPY`.
- `IMPORT`, `EXPORT` and `COPY` can read and write any file the program can. Call
  `db.set_file_access(false)` before running SQL from someone you do not trust.
