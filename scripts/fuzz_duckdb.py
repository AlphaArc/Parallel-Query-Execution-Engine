"""Differential test: random SQL queries must give the same answer in PQE and DuckDB.

Each query runs under several PQE configurations (threads, vector size, morsel
size, dense or hashed GROUP BY). Corrupted queries are also sent to PQE, which
must report an error or an answer for each, and never crash.

  python scripts/fuzz_duckdb.py --queries 2000 --seed 1

Exit code 0 = no mismatches. A run is reproducible from its seed.

Known differences, handled here rather than reported:
  - PQE stores Price and Discount as FLOAT32 but computes in FLOAT64, so the
    DuckDB table holds the FLOAT32 values widened to DOUBLE.
  - PQE decimal literals are FLOAT64; DuckDB gets them as 1.5e0, because a
    plain 1.5 would be a DECIMAL there.
  - PQE integers wrap at 64 bits; DuckDB raises an error (query skipped).
  - NaN: PQE comparisons follow IEEE 754, DuckDB treats NaN as the largest
    value. The generator only divides by values that cannot be zero.
"""

import argparse
import collections
import math
import os
import random
import re
import subprocess
import sys
import tempfile

import pqe_common

COLUMNS = ["TransactionID", "CustomerID", "Quantity", "Price", "Discount", "CategoryID"]
INT_COLUMNS = ["TransactionID", "CustomerID", "Quantity", "CategoryID"]
FLOAT_COLUMNS = ["Price", "Discount"]
GROUP_COLUMNS = ["Quantity", "CategoryID", "CustomerID"]

# Run at the same time: 8 threads in total.
CONFIGS = [
    ["--threads", "4", "--morsel-size", "250"],
    ["--threads", "1", "--vector-size", "7", "--morsel-size", "333"],
    ["--threads", "3", "--vector-size", "64", "--morsel-size", "100", "--no-dense-groups"],
]


def write_table(path, rows, rng):
    """Small value ranges (many ties and groups), some negatives and zeros."""
    with open(path, "w", newline="\n") as f:
        f.write(",".join(COLUMNS) + ",StoreRegion\n")
        for i in range(rows):
            customer = rng.choice([rng.randint(1, 40), rng.randint(3000, 200000)])
            f.write(f"{i + 1},{customer},{rng.randint(-5, 50)},{rng.randint(1, 5000000) / 100:.2f},"
                    f"{rng.randint(0, 10) / 100:.2f},{rng.randint(0, 9)},North\n")


class Generator:
    def __init__(self, rng):
        self.rng = rng

    def pick(self, *options):
        return self.rng.choice(options)()

    def case(self, word):
        return self.rng.choice([word, word, word.lower(), word.upper()])

    def integer(self):
        return str(self.rng.choice([0, 1, 2, 5, 9, 25, 49, 1000, self.rng.randint(0, 60), self.rng.randint(0, 200000)]))

    def decimal(self):
        return self.rng.choice(["0.05", "0.1", "1.5", "1000.5", f"{self.rng.uniform(0, 60000):.3f}", f"{self.rng.random():.9f}"])

    def int_expr(self, depth):
        r = self.rng
        if depth <= 0 or r.random() < 0.4:
            return self.case(r.choice(INT_COLUMNS))
        a = self.int_expr(depth - 1)
        return self.pick(
            lambda: f"({a} {r.choice('+-')} {self.int_expr(depth - 1)})",
            lambda: f"({a} {r.choice('+-*')} {r.randint(0, 9)})",
            lambda: f"(- {a})",
            lambda: f"({r.randint(-9, 9)} - {a})",
        )

    def divisor(self):
        return self.pick(lambda: "TransactionID", lambda: "Price", lambda: str(self.rng.randint(1, 9)),
                         lambda: "(Quantity * Quantity + 1)", lambda: "(Discount + 1)", lambda: "-2.5")

    def float_expr(self, depth):
        r = self.rng
        if depth <= 0 or r.random() < 0.3:
            return self.case(r.choice(FLOAT_COLUMNS))
        return self.pick(
            lambda: f"({self.float_expr(depth - 1)} {r.choice('+-*')} {self.number(depth - 1)})",
            lambda: f"({self.decimal()} {r.choice('+-*')} {self.number(depth - 1)})",
            lambda: f"({self.number(depth - 1)} / {self.divisor()})",
            lambda: f"CAST({self.int_expr(depth - 1)} AS DOUBLE)",
            lambda: f"(- {self.float_expr(depth - 1)})",
        )

    def number(self, depth):
        return self.pick(lambda: self.int_expr(depth), lambda: self.float_expr(depth))

    def predicate(self, depth):
        r = self.rng
        op = r.choice(["=", "<>", "!=", "<", "<=", ">", ">="])
        neg = r.choice(["", "", "NOT "])
        if depth > 0 and r.random() < 0.55:
            a, b = self.predicate(depth - 1), self.predicate(depth - 1)
            return self.pick(
                lambda: f"{a} {self.case('AND')} {b}",      # precedence decides
                lambda: f"{a} {self.case('OR')} {b}",
                lambda: f"({a} OR {b})",
                lambda: f"NOT ({a})",
                lambda: f"(({a}) {r.choice(['=', '<>'])} ({b}))",
            )
        return self.pick(
            lambda: f"{self.int_expr(1)} {op} {self.integer()}",
            lambda: f"{self.integer()} {op} {self.int_expr(1)}",
            lambda: f"{self.float_expr(1)} {op} {self.decimal()}",
            lambda: f"{self.number(2)} {op} {self.number(2)}",
            lambda: f"{self.number(1)} {neg}BETWEEN {self.integer()} AND {self.integer()}",
            lambda: f"{r.choice(INT_COLUMNS)} {neg}IN ({', '.join(self.integer() for _ in range(r.randint(1, 6)))})",
            lambda: r.choice(["TRUE", "FALSE", "Discount = 0.05", "Quantity > 1000"]),
        )

    def aggregate(self):
        fn = self.case(self.rng.choice(["SUM", "MIN", "MAX", "AVG", "COUNT"]))
        return self.pick(lambda: "COUNT(*)", lambda: f"{fn}({self.number(2)})", lambda: f"{fn}({self.number(0)})")

    def over_aggregates(self):
        r = self.rng
        return self.pick(
            self.aggregate, self.aggregate,
            lambda: f"{self.aggregate()} {r.choice('+-')} {self.aggregate()}",
            lambda: f"{self.aggregate()} / (COUNT(*) + 1)",
            lambda: f"{self.aggregate()} * {self.decimal()}",
            lambda: f"{self.aggregate()} > {self.integer()}",
        )

    def where(self):
        return f" {self.case('WHERE')} {self.predicate(self.rng.randint(0, 3))}" if self.rng.random() < 0.75 else ""

    def limit(self):
        return f" LIMIT {self.rng.choice([0, 1, 5, 100])}" if self.rng.random() < 0.5 else ""

    def query(self):
        """Returns (sql, ordered). A LIMIT always comes with a total order."""
        r = self.rng
        table = r.choice(["lineitem", "LineItem"])
        kind = r.random()
        if kind < 0.3:          # rows; TransactionID is unique
            items = [r.choice([self.number(2), self.number(0), self.predicate(1)]) for _ in range(r.randint(1, 4))]
            sql = f"SELECT {', '.join(items)} FROM {table}{self.where()}"
            if r.random() < 0.6:
                keys = r.sample([str(r.randint(1, len(items))), self.number(1), "CategoryID"], r.randint(0, 2))
                keys = [k + r.choice(["", " ASC", " DESC"]) for k in keys] + ["TransactionID" + r.choice(["", " DESC"])]
                return f"{sql} ORDER BY {', '.join(keys)}{self.limit()}", True
            return sql, False
        aggs = [self.over_aggregates() for _ in range(r.randint(1, 4))]
        having = ""
        if r.random() < 0.3:
            having = f" HAVING {self.aggregate()} {r.choice(['<', '>'])} {self.decimal()}"
            if r.random() < 0.3:
                having += f" {r.choice(['AND', 'OR'])} NOT COUNT(*) < {self.integer()}"
        if kind < 0.55:         # ungrouped
            return f"SELECT {', '.join(aggs)} FROM {table}{self.where()}{having}", True
        keys = r.sample(GROUP_COLUMNS, r.randint(1, 3))
        keys = [k if r.random() < 0.7 else r.choice([f"({k} * 3 - 1)", f"({k} > 4)", f"(- {k})"]) for k in keys]
        items = [f"{k} AS k{i}" for i, k in enumerate(keys)] + aggs
        group = [r.choice([k, str(i + 1), f"k{i}"]) for i, k in enumerate(keys)]
        sql = f"SELECT {', '.join(items)} FROM {table}{self.where()} GROUP BY {', '.join(group)}{having}"
        if r.random() < 0.6:
            order = [r.choice([k, str(i + 1), f"k{i}"]) + r.choice(["", " DESC"]) for i, k in enumerate(keys)]
            r.shuffle(order)
            if r.random() < 0.4:
                order.insert(0, "COUNT(*) DESC")
            return f"{sql} ORDER BY {', '.join(order)}{self.limit()}", True
        return sql, False


def corrupt(sql, rng):
    tokens = re.findall(r"[A-Za-z_]\w*|\d+(?:\.\d+)?|[<>!]=|<>|\S", sql)
    for _ in range(rng.randint(1, 3)):
        i = rng.randrange(len(tokens))
        action = rng.randrange(4)
        if action == 0 and len(tokens) > 1:
            del tokens[i]
        elif action == 1:
            tokens.insert(i, rng.choice(tokens))
        elif action == 2:
            tokens[i] = rng.choice(["(", ")", ",", "*", "NULL", "BY", "SUM", "1e999", "99999999999", ".", "@", "\u00e9", "AS", "0"])
        else:
            j = rng.randrange(len(tokens))
            tokens[i], tokens[j] = tokens[j], tokens[i]
    return " ".join(tokens)


def parse_value(text):
    if text == "NULL":
        return None
    if text in ("true", "false"):
        return text == "true"
    try:
        return int(text)
    except ValueError:
        return float(text)


def read_results(run, name):
    """Returns one entry per query: a list of rows, or an error string."""
    process, out_path = run
    err = process.communicate(timeout=600)[1]
    results = []
    with open(out_path, encoding="utf-8", errors="replace") as f:
        lines = iter(f.read().splitlines())
    for line in lines:
        m = re.match(r"\[SQL\] (\d+) (ok (\d+)|error.*)$", line)
        if not m:
            continue
        if int(m.group(1)) != len(results) + 1:
            sys.exit(f"Error: result {m.group(1)} out of order ({name})")
        if m.group(3) is None:
            results.append(m.group(2))
        else:
            results.append([tuple(parse_value(v) for v in next(lines).split("\t")) for _ in range(int(m.group(3)))])
    if process.returncode not in (0, 1):
        sys.exit(f"Error: PQE crashed (exit code {process.returncode}) after query {len(results)} ({name})\n"
                 + err.decode("utf-8", "replace"))
    return results


def same_value(a, b):
    if a is None or b is None or isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    if type(a) is not type(b):
        return False
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    # Floating-point sums depend on the order of addition.
    return a == b or math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-5)


def sort_key(row):
    return tuple((v is None, 0 if v is None else float(f"{float(v):.6g}")) for v in row)


def canonical(rows, ordered):
    """Rows in a comparable order. Unordered results sort on their exact columns
    first, because rounding could order near-equal floats differently."""
    if ordered:
        return rows
    return sorted(rows, key=lambda row: (sort_key([v for v in row if not isinstance(v, float)]),
                                         sort_key([v for v in row if isinstance(v, float)])))


def same_rows(a, b):
    return len(a) == len(b) and all(len(x) == len(y) and all(same_value(p, q) for p, q in zip(x, y)) for x, y in zip(a, b))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--rows", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--exe", help="path of pqe_engine (default: search build/bin)")
    args = ap.parse_args()

    import duckdb

    exe = pqe_common.find_engine(args.exe)
    rng = random.Random(args.seed)
    gen = Generator(rng)
    queries = [gen.query() for _ in range(args.queries)]
    corrupted = [corrupt(rng.choice(queries)[0], rng) for _ in range(args.queries)]

    with tempfile.TemporaryDirectory(prefix="pqe_fuzz_") as tmp:
        data = os.path.join(tmp, "table.csv")
        write_table(data, args.rows, rng)

        def start(statements, name, config):
            path = os.path.join(tmp, name + ".sql")
            out_path = os.path.join(tmp, name + ".tsv")
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(";\n".join(statements))
            with open(out_path, "wb") as out:
                return subprocess.Popen([exe, "--data", data, "--sql-file", path, "--sql-format", "tsv", *config],
                                        stdout=out, stderr=subprocess.PIPE), out_path

        runs = [start([q for q, _ in queries], f"queries{i}", config) for i, config in enumerate(CONFIGS)]

        con = duckdb.connect()
        con.execute("SET threads = 1")
        types = {c: "FLOAT" if c in FLOAT_COLUMNS else "BIGINT" for c in COLUMNS} | {"StoreRegion": "VARCHAR"}
        select = ", ".join(f"CAST({c} AS DOUBLE) AS {c}" if c in FLOAT_COLUMNS else c for c in COLUMNS)
        con.execute(f"CREATE TABLE lineitem AS SELECT {select} FROM read_csv(?, header = true, columns = {types})", [data])

        expected = []
        skipped = collections.Counter()
        for sql, ordered in queries:
            try:
                rows = con.execute(re.sub(r"(\d\.\d+)", r"\1e0", sql)).fetchall()
                wraps = any(isinstance(v, int) and abs(v) >= 2**63 for row in rows for v in row)
                expected.append(None if wraps else canonical(rows, ordered))
                if wraps:
                    skipped["integer result needs more than 64 bits"] += 1
            except duckdb.OutOfRangeException:
                expected.append(None)
                skipped["integer overflow in DuckDB"] += 1

        failures = 0
        for config, run in zip(CONFIGS, runs):
            name = " ".join(config)
            results = read_results(run, name)
            if len(results) != len(queries):
                sys.exit(f"Error: {len(results)} results for {len(queries)} queries ({name})")
            for i, ((sql, ordered), want, got) in enumerate(zip(queries, expected, results)):
                if want is None or (isinstance(got, list) and same_rows(canonical(got, ordered), want)):
                    continue
                failures += 1
                if failures <= 10:
                    print(f"[MISMATCH] seed {args.seed}, query {i + 1} ({name})\n  {sql}")
                    if isinstance(got, str):
                        print(f"  PQE:    {got}")
                    else:
                        print(f"  PQE:    {len(got)} rows {got[:3]}\n  DuckDB: {len(want)} rows {want[:3]}")

        garbage = read_results(start(corrupted, "corrupted", CONFIGS[0]), "corrupted queries")
        if len(garbage) != len(corrupted):
            sys.exit(f"Error: {len(garbage)} results for {len(corrupted)} corrupted queries")

    compared = sum(e is not None for e in expected)
    nonempty = sum(bool(e) for e in expected)
    rejected = sum(isinstance(g, str) for g in garbage)
    print(f"seed {args.seed}: {compared} queries compared with DuckDB {duckdb.__version__} under {len(CONFIGS)} "
          f"configurations ({nonempty} with rows), {failures} mismatches")
    for reason, count in skipped.items():
        print(f"  skipped {count}: {reason}")
    print(f"  corrupted queries: {len(garbage)} sent, {rejected} rejected with an error, no crashes")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
