"""Vector-size sweep for the generic (vectorized) engine.

For each vector size, runs pqe_engine with --engine both and records, per
query, the generic engine's T1 and TN latency and its ratio to the
hand-written (fused) kernels at TN. Writes a CSV and a Markdown table.

The question it answers: how much does interpreting a query plan cost, and
how does that cost change with the number of rows processed per vector?
Small vectors pay the per-vector dispatch cost often; very large vectors
spill intermediate results out of the L1/L2 caches.

Example:
    python scripts/run_vector_size_sweep.py --threads 8 --sizes 64 256 1024 2048 8192 65536
"""

import argparse
import csv
import os
import platform
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pqe_common import METADATA_QUERIES, find_engine  # noqa: E402

LINE = re.compile(
    r"^\[GENERIC\] (Q\d+): T1 = ([\d.]+) ms \| TN = ([\d.]+) ms \| speedup = ([\d.]+)x"
    r"(?: \| fused TN = ([\d.]+) ms \| generic/fused = ([\d.]+)x)?"
)


def run_once(exe, data, threads, vector_size, repeat, warmup, morsel_size, dense):
    cmd = [exe, "--data", data, "--threads", str(threads), "--repeat", str(repeat),
           "--warmup", str(warmup), "--morsel-size", str(morsel_size), "--inspect", "0",
           "--engine", "both", "--vector-size", str(vector_size)]
    if not dense:
        cmd.append("--no-dense-groups")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"Error: engine failed for vector size {vector_size}:\n{result.stdout}\n{result.stderr}")
    rows = {}
    for line in result.stdout.splitlines():
        m = LINE.match(line.strip())
        if m:
            q, t1, tn, sp, fused, ratio = m.groups()
            rows[q] = {
                "t1_ms": float(t1), "tn_ms": float(tn), "speedup": float(sp),
                "fused_tn_ms": float(fused) if fused else None,
                "generic_over_fused": float(ratio) if ratio else None,
            }
    if not rows:
        sys.exit(f"Error: no [GENERIC] lines in engine output for vector size {vector_size}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/tpch/lineitem_sf1.csv", help="Path to TPC-H lineitem CSV")
    parser.add_argument("--exe", default=None, help="Path to pqe_engine (default: search build/bin)")
    parser.add_argument("--threads", type=int, default=8, help="TN thread count")
    parser.add_argument("--sizes", nargs="+", type=int,
                        default=[16, 64, 256, 1024, 2048, 4096, 16384, 65536], help="Vector sizes to sweep")
    parser.add_argument("--repeat", type=int, default=7, help="Timed runs per query; the median is reported")
    parser.add_argument("--warmup", type=int, default=2, help="Untimed warm-up runs per query")
    parser.add_argument("--morsel-size", type=int, default=100000, help="Rows per morsel")
    parser.add_argument("--no-dense-groups", action="store_true", help="Always hash GROUP BY keys")
    parser.add_argument("--out", default="vector_size_sweep", help="Output path prefix (.csv and .md are added)")
    args = parser.parse_args()

    exe = find_engine(args.exe)
    for v in args.sizes:
        if not 1 <= v <= 65536:
            sys.exit(f"Error: vector size {v} is outside 1..65536")

    results = {}
    for v in args.sizes:
        print(f"[sweep] vector size {v} ...", flush=True)
        results[v] = run_once(exe, args.data, args.threads, v, args.repeat, args.warmup,
                              args.morsel_size, not args.no_dense_groups)

    queries = [q for q in results[args.sizes[0]] if q not in METADATA_QUERIES]

    with open(args.out + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["vector_size", "query", "t1_ms", "tn_ms", "speedup", "fused_tn_ms", "generic_over_fused"])
        for v in args.sizes:
            for q in queries:
                r = results[v].get(q)
                if r:
                    w.writerow([v, q, r["t1_ms"], r["tn_ms"], r["speedup"], r["fused_tn_ms"], r["generic_over_fused"]])

    def table(metric, title, fmt):
        lines = [f"### {title}", "", "| Vector size | " + " | ".join(queries) + " |",
                 "|---:|" + "---:|" * len(queries)]
        for v in args.sizes:
            cells = []
            for q in queries:
                val = results[v].get(q, {}).get(metric)
                cells.append(fmt.format(val) if val is not None else "n/a")
            lines.append(f"| {v} | " + " | ".join(cells) + " |")
        return "\n".join(lines)

    md = [
        "# Generic engine: vector-size sweep",
        "",
        f"- Machine: {platform.processor() or platform.machine()} ({os.cpu_count()} logical CPUs), {platform.system()}",
        f"- Data: `{args.data}`; TN = {args.threads} threads; morsel size {args.morsel_size} rows",
        f"- Median of {args.repeat} runs after {args.warmup} warm-up run(s), per query",
        f"- GROUP BY: {'always hashed' if args.no_dense_groups else 'direct array for single keys in [0, 4096), else hashed'}",
        "- `generic/fused` < 1 means the generic engine was faster than the hand-written kernels.",
        "  The fused Q2-Q10 kernels materialise a row-id list before aggregating; the generic",
        "  engine aggregates inside the pipeline, which explains most of its wins.",
        "",
        table("t1_ms", "Generic engine, 1 thread (ms)", "{:.2f}"),
        "",
        table("tn_ms", f"Generic engine, {args.threads} threads (ms)", "{:.2f}"),
        "",
        table("generic_over_fused", f"Generic / fused latency at {args.threads} threads", "{:.2f}x"),
        "",
    ]
    with open(args.out + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(md))
    print(f"\nWrote {args.out}.csv and {args.out}.md")


if __name__ == "__main__":
    main()
