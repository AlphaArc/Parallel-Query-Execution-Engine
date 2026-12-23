"""Shared helpers for the PQE benchmark scripts."""

import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_engine(explicit=None):
    """Return the path of the pqe_engine binary.

    Checks, in order: an explicit path, then build/bin/ for single-config
    generators (Makefiles, Ninja) and build/bin/<Config>/ for multi-config
    generators (Visual Studio, Xcode), with and without the .exe suffix.
    Exits with a build hint if nothing is found.
    """
    if explicit:
        if os.path.isfile(explicit):
            return explicit
        sys.exit(f"Error: engine binary not found at {explicit}")

    bin_dir = os.path.join(BASE_DIR, "build", "bin")
    candidates = []
    for sub in ("", "Release", "RelWithDebInfo", "MinSizeRel", "Debug"):
        for name in ("pqe_engine.exe", "pqe_engine"):
            candidates.append(os.path.join(bin_dir, sub, name))
    for path in candidates:
        if os.path.isfile(path):
            return path

    sys.exit(
        "Error: pqe_engine not found under build/bin/.\n"
        "Build it first:  cmake -B build -DCMAKE_BUILD_TYPE=Release && "
        "cmake --build build --config Release\n"
        "or pass its location with --exe."
    )


# The benchmark queries, as run by DuckDB. PQE implements the same logic in
# C++ (src/main.cpp). Q2: PQE materialises a selection vector of matching row
# IDs; DuckDB counts the matching rows. Fetching every matching row into
# Python objects (the old SELECT *) mostly measured Python, not DuckDB.
QUERIES = {
    "Q1": "SELECT COUNT(*) FROM lineitem",
    "Q2": "SELECT COUNT(*) FROM lineitem WHERE Quantity > 25 AND CategoryID = 2",
    "Q3": "SELECT COUNT(*), SUM(Price), AVG(Price), MIN(Price), MAX(Price) FROM lineitem WHERE Quantity > 25",
    "Q4": "SELECT CategoryID, COUNT(*), SUM(Quantity), SUM(Price), MIN(Price), MAX(Price) FROM lineitem GROUP BY CategoryID",
    "Q5": "SELECT SUM(Price * (1.0 - Discount) * Quantity) FROM lineitem WHERE CategoryID = 1",
    "Q6": "SELECT COUNT(*) FROM lineitem WHERE Quantity > 45",
    "Q7": "SELECT COUNT(*), SUM(Price), AVG(Price), MIN(Price), MAX(Price) FROM lineitem WHERE Quantity > 20 AND CategoryID = 5",
    "Q8": "SELECT CategoryID, COUNT(*), SUM(Quantity), SUM(Price), MIN(Price), MAX(Price) FROM lineitem WHERE Quantity > 25 GROUP BY CategoryID",
    "Q9": "SELECT SUM(Price * (1.0 - Discount) * Quantity) FROM lineitem",
    "Q10": "SELECT SUM(Quantity) FROM lineitem WHERE CategoryID = 4",
}

# Queries both engines answer from row-count metadata without scanning data.
# They are shown but excluded from wins, speedups and Amdahl fits.
METADATA_QUERIES = {"Q1"}


def median(values):
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def run_duckdb(data_path, threads, repeat=5, warmup=1):
    """Median latency in ms per query, with DuckDB limited to `threads`
    threads (the same count PQE gets) and `warmup` untimed runs first."""
    import duckdb
    import time

    con = duckdb.connect(database=":memory:")
    con.execute(f"SET threads = {int(threads)}")
    con.execute(f"CREATE TABLE lineitem AS SELECT * FROM read_csv_auto('{data_path}')")

    results = {}
    for q, sql in QUERIES.items():
        for _ in range(warmup):
            con.execute(sql).fetchall()
        times = []
        for _ in range(repeat):
            t0 = time.perf_counter()
            con.execute(sql).fetchall()
            times.append((time.perf_counter() - t0) * 1000.0)
        results[q] = median(times)
    return results
