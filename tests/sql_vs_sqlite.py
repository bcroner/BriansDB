"""Random SQL, run by BriansDB and by SQLite (Python's sqlite3), compared.

    python3 tests/sql_vs_sqlite.py path/to/sql_driver [statements] [seed]

Covers INSERT, UPDATE, DELETE, transactions, unique keys, and SELECT with
joins, grouping, subqueries, ordering and limits, with and without indexes. The
generator stays inside the dialect both share: BriansDB reports an error where
SQLite converts types silently or returns NULL for a division by zero.
"""
import csv, io, random, sqlite3, subprocess, sys

driver, count, seed = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4000, int(sys.argv[3]) if len(sys.argv) > 3 else 1
R = random.Random(seed)
proc = subprocess.Popen([driver], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
lite = sqlite3.connect(":memory:", isolation_level=None)

def ours(sql):
    proc.stdin.write(sql + "\n"); proc.stdin.flush()
    head = proc.stdout.readline().rstrip("\n")
    lines = []
    while (l := proc.stdout.readline()) != ".\n":
        if not l: raise SystemExit("driver stopped at: " + sql)
        lines.append(l)
    return head, "".join(lines)

def norm(v):
    if v is None or v == "": return None
    try: return round(float(v), 9) + 0.0
    except ValueError: return v

TABLES = {"t": ["id", "a", "b", "x", "s"], "u": ["id", "a", "y", "s"], "w": ["k", "a", "s"]}
INT, REAL, TEXT = {"id", "a", "b", "k"}, {"x", "y"}, {"s"}
WORDS = ["ann", "Bob", "cat", "Dog", "eel", "fox", "ann b", "zed", "it''s", "caf\u00e9"]

def lit(kind):
    if R.random() < .06: return "NULL"
    if kind == "i": return str(R.randint(-9, 30))
    if kind == "r": return str(R.randint(-40, 40) / 4)
    return "'" + R.choice(WORDS) + "'"
def col(scope, names): 
    c = [(q, n) for q, t in scope for n in TABLES[t] if n in names]
    if not c: return None
    q, n = R.choice(c); return f"{q}.{n}"
def num(scope, d=0):
    r = R.random()
    if d > 2 or r < .45: return col(scope, INT | REAL) or lit("i")
    if r < .65: return lit(R.choice("ir"))
    if r < .85: return f"({num(scope, d+1)} {R.choice('+-*')} {num(scope, d+1)})"
    if r < .88: return f"abs({num(scope, d+1)})"
    if r < .91: return f"length({text(scope)})"
    if r < .94: return f"coalesce({num(scope, d+1)}, {lit('i')})"
    if r < .96: return f"({col(scope, INT) or '7'} {R.choice(['/', '%'])} {R.choice([-3, -1, 2, 5])})"
    return f"case when {cond(scope, d+1)} then {num(scope, d+1)} else {num(scope, d+1)} end"
def text(scope, d=0):
    r = R.random()
    if r < .6: return col(scope, TEXT) or lit("s")
    if r < .8: return lit("s")
    if r < .85: return f"upper({col(scope, TEXT) or lit('s')})"
    if r < .92: return f"substr({col(scope, TEXT) or lit('s')}, {R.randint(1, 4)}, {R.randint(0, 3)})"
    return f"({col(scope, TEXT) or lit('s')} || '-' || {lit('s')})"
def cond(scope, d=0):
    r = R.random()
    if d < 3 and r < .3: return f"({cond(scope, d+1)} {R.choice(['AND', 'OR'])} {cond(scope, d+1)})"
    if d < 3 and r < .36: return f"NOT {cond(scope, d+1)}"
    op = R.choice(["=", "=", "!=", "<", "<=", ">", ">="])
    if r < .6: return f"{col(scope, INT | REAL)} {op} {lit(R.choice('iir'))}"
    if r < .66: return f"{num(scope, 2)} {op} {num(scope, 2)}"
    if r < .74: return f"{text(scope)} {op} {text(scope)}"
    if r < .79: return f"{num(scope, 2)} {R.choice(['', 'NOT '])}BETWEEN {lit('i')} AND {lit('i')}"
    if r < .85: return f"{num(scope, 2)} {R.choice(['', 'NOT '])}IN ({', '.join(lit('i') for _ in range(R.randint(1, 5)))})"
    if r < .89:
        t = R.choice(list(TABLES)); inner = [(t, t)]
        return f"{num(scope, 2)} {R.choice(['', 'NOT '])}IN (SELECT {col(inner, INT)} FROM {t} WHERE {cond(inner, 3)})"
    if r < .92: return f"{col(scope, INT | REAL | TEXT)} IS {R.choice(['', 'NOT '])}NULL"
    if r < .97: return f"{text(scope)} {R.choice(['', 'NOT '])}LIKE '{R.choice(['%n%', 'a%', '_o_', '%', 'c%t', 'CAF_', '%b'])}'"
    t = R.choice(list(TABLES)); inner = [(t, t)]
    return f"EXISTS (SELECT 1 FROM {t} WHERE {cond(inner, 3)})"

def select():
    names = R.sample(["t", "u", "w", "t"], R.choice([1, 1, 1, 2, 2, 3]))
    scope, frm = [], ""
    for i, t in enumerate(names):
        q = "abc"[i]
        scope.append((q, t))
        if i == 0: frm = f"{t} {q}"; continue
        eq = f"{q}.a = {R.choice('ab' if i > 1 else 'a')}.a" if R.random() < .7 else cond(scope, 2)
        if R.random() < .3: eq += f" AND {cond(scope, 2)}"
        frm += f" {R.choice(['JOIN', 'LEFT JOIN'])} {t} {q} ON {eq}"
    where = f" WHERE {cond(scope)}" if R.random() < .75 else ""
    if R.random() < .3:
        g = [col(scope, INT | TEXT) for _ in range(R.randint(0, 2))]
        aggs = []
        for _ in range(R.randint(1, 3)):
            f = R.choice(["count(*)", "count", "sum", "avg", "min", "max", "count(distinct", "sum(distinct", "maxs"])
            c = col(scope, INT | REAL)
            aggs.append(f if f == "count(*)" else f"max({col(scope, TEXT)})" if f == "maxs" else f"{f} {c})" if "(" in f else f"{f}({c})")
        having = f" HAVING {R.choice(aggs[:1])} IS NOT NULL AND count(*) {R.choice(['>', '<='])} {R.randint(0, 4)}" if R.random() < .4 and g else ""
        outs = g + aggs
        q = f"SELECT {', '.join(outs)} FROM {frm}{where}" + (f" GROUP BY {', '.join(g)}" if g else "") + having
    else:
        outs = [R.choice([num, text, num])(scope) for _ in range(R.randint(1, 4))]
        q = f"SELECT {'DISTINCT ' if R.random() < .2 else ''}{', '.join(f'{o} AS c{i}' for i, o in enumerate(outs))} FROM {frm}{where}"
    ordered = R.random() < .6
    if ordered:   # by every column, so that the order is fully determined
        o = list(range(1, len(outs) + 1)); R.shuffle(o)
        q += " ORDER BY " + ", ".join(f"{i}{R.choice(['', ' DESC'])}" for i in o)
        if R.random() < .5: q += f" LIMIT {R.randint(0, 12)}" + (f" OFFSET {R.randint(0, 5)}" if R.random() < .5 else "")
    return q, ordered

def change():
    t = R.choice(list(TABLES)); cols = TABLES[t]; r = R.random(); sc = [(t, t)]
    kind = lambda c: "i" if c in INT else "r" if c in REAL else "s"
    if r < .6:
        rows = []
        for _ in range(R.choice([1, 1, 2, 5])):
            v = [lit(kind(c)) for c in cols]
            if t != "w": v[0] = str(R.randint(1, 400))
            rows.append("(" + ", ".join(v) + ")")
        return f"INSERT INTO {t} VALUES {', '.join(rows)}"
    if r < .82:
        c = R.choice(cols)
        val = {"i": lambda: R.choice([lit("i"), f"{c} + {R.randint(-3, 3)}"]), "r": lambda: R.choice([lit("r"), f"{c} * 0.5"]) , "s": lambda: text(sc)}[kind(c)]()
        # SQLite checks unique keys after each row, BriansDB after the whole statement
        # (the standard's rule), so "id = id + 1" is left out.
        if c in ("id", "k") or t == "w" and c == "a": val = lit("i")
        return f"UPDATE {t} SET {c} = {val} WHERE {cond(sc, 1)}"
    if r < .9: return f"DELETE FROM {t} WHERE {cond(sc, 2)} AND {cols[0]} % 3 = {R.randint(0, 2)}"
    return R.choice(["BEGIN", "BEGIN", "COMMIT", "ROLLBACK"])

setup = ["CREATE TABLE t (id INTEGER NOT NULL PRIMARY KEY, a INTEGER, b INTEGER, x REAL, s TEXT)",
         "CREATE TABLE u (id INTEGER NOT NULL PRIMARY KEY, a INTEGER, y REAL, s TEXT)", "CREATE TABLE w (k INTEGER, a INTEGER, s TEXT, UNIQUE (k, a))"]
for s in setup:
    assert ours(s)[0] == "OK"; lite.execute(s)
indexes = {"ia": "t(a)", "ib": "t(b, a)", "iu": "u(a)", "is1": "t(s)", "iw": "w(a)", "ix": "t(x)"}
made, stats, refused = set(), {"select": 0, "change": 0, "rows": 0, "refused": 0}, 0
for n in range(count):
    if R.random() < .02:
        i = R.choice(list(indexes))
        sql = f"DROP INDEX {i}" if i in made else f"CREATE INDEX {i} ON {indexes[i]}"
        if not lite.in_transaction:
            made ^= {i}
            assert ours(sql)[0] == "OK", sql
            lite.execute(sql)
    is_select = R.random() < .6
    sql, ordered = select() if is_select else (change(), False)
    try: want, err = lite.execute(sql).fetchall(), None
    except sqlite3.Error as e: want, err = [], str(e)
    head, body = ours(sql)
    if (head != "OK") != (err is not None): sys.exit(f"seed {seed} #{n}\n{sql}\nsqlite: {err or 'ok'}\nours:   {head}")
    if err: stats["refused"] += 1; continue
    stats["select" if is_select else "change"] += 1
    if is_select:
        got = [tuple(norm(v) for v in r) for r in csv.reader(io.StringIO(body))] if body.strip("\n") else [(None,)] * body.count("\n")
        want = [tuple(norm(v) for v in r) for r in want]
        got = [g if g else (None,) for g in got]
        key = lambda r: [(v is not None, str(type(v)), v if v is not None else 0) for v in r]
        if not ordered: got.sort(key=key); want.sort(key=key)
        if got != want: sys.exit(f"seed {seed} #{n}\n{sql}\nsqlite: {want[:8]} ({len(want)})\nours:   {got[:8]} ({len(got)})")
        stats["rows"] += len(want)
print(f"seed {seed}: agreed with SQLite on", ", ".join(f"{v} {k}" for k, v in stats.items()))
