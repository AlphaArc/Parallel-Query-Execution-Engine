import sys
import subprocess
import re
import duckdb
import time
import argparse
import os
import webbrowser
import platform
import datetime

from pqe_common import find_engine, run_duckdb, METADATA_QUERIES, QUERIES

def run_pqe_engine(data_path, threads, exe_path, repeat):
    print(f"Running PQE Engine on {threads} threads with TPC-H benchmark...")
    cmd = [exe_path, "--data", data_path, "--threads", str(threads), "--repeat", str(repeat)]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print("Error running PQE Engine:")
        print(result.stderr)
        return None, None
        
    output = result.stdout
    print(output)
    
    pqe_metrics = {}
    simd_metrics = {}
    
    current_q = None
    is_simd = False
    for line in output.split('\n'):
        if "[TELEMETRY - PARALLEL SPEEDUP]" in line:
            is_simd = False
            match = re.search(r'(Q\d+):', line)
            if match:
                current_q = match.group(1)
        elif "[TELEMETRY - SIMD SPEEDUP" in line:
            is_simd = True
            
            arch_match = re.search(r'\[TELEMETRY - SIMD SPEEDUP \((.*?)\)\]', line)
            if arch_match:
                simd_metrics['arch'] = arch_match.group(1)
                
            match = re.search(r'(Q\d+):', line)
            if match:
                current_q = match.group(1)
            
            match_time = re.search(r'([\d\.]+)\s+ms', line)
            if match_time and current_q:
                simd_metrics[current_q] = float(match_time.group(1))

        elif "-> Par Time (TN):" in line and current_q and not is_simd:
            match = re.search(r'([\d\.]+)\s+ms', line)
            if match:
                pqe_metrics[current_q] = float(match.group(1))
                
    return pqe_metrics, simd_metrics

run_pqe = run_pqe_engine

def generate_html(pqe, duck, simd, data_path, threads, repeat, output_html="benchmark_dashboard.html"):
    print("Generating TPC-H HTML Benchmark Dashboard...")
    
    sample_records = []
    total_records = 0
    try:
        with open(data_path, "r", encoding="utf-8") as f:
            header = f.readline().strip().split(",")
            for line in f:
                total_records += 1
                if len(sample_records) < 5:
                    sample_records.append(line.strip().split(","))
    except Exception as e:
        print("Could not read CSV for sample data:", e)
        header = []

    queries = {
        "Q1": ("COUNT(*) (row-count metadata, no scan)", "SELECT COUNT(*) FROM lineitem;", "-", "-"),
        "Q2": ("Two-predicate filter (PQE builds a selection vector; DuckDB counts)", "SELECT COUNT(*) FROM lineitem WHERE Quantity > 25 AND CategoryID = 2;", "Zero-copy scanning and tight columnar loops", "Vectorized filter pushdown"),
        "Q3": ("TPC-H Filter + Multi-Metric Agg", "SELECT COUNT(*), SUM(Price), AVG(Price), MIN(Price), MAX(Price) FROM lineitem WHERE Quantity > 25;", "Hardware AVX2 SIMD Gather/Accumulate and cache locality", "Vectorized aggregation primitives"),
        "Q4": ("TPC-H Hash GROUP BY Line#", "SELECT CategoryID, COUNT(*), SUM(Quantity), SUM(Price), MIN(Price), MAX(Price) FROM lineitem GROUP BY CategoryID;", "Lock-Free Thread-Local Maps for low cardinality", "Optimized hash table probing and vectorization"),
        "Q5": ("TPC-H Q1 Filtered Net Sales", "SELECT SUM(Price * (1.0 - Discount) * Quantity) FROM lineitem WHERE CategoryID = 1;", "Hardware SIMD AVX2 intrinsic arithmetic", "Vectorized expression evaluation"),
        "Q6": ("TPC-H High-Selectivity Filter", "SELECT COUNT(*) FROM lineitem WHERE Quantity > 45;", "Branch-optimized row selection via sequential scanning", "Optimized filter pushdown"),
        "Q7": ("Multi-Predicate + Price Agg", "SELECT COUNT(*), SUM(Price), AVG(Price), MIN(Price), MAX(Price) FROM lineitem WHERE Quantity > 20 AND CategoryID = 5;", "AVX2 SIMD vector gather and cache-conscious reduction", "Multi-column vectorized evaluation"),
        "Q8": ("TPC-H Filtered Hash GROUP BY", "SELECT CategoryID, COUNT(*), SUM(Quantity), SUM(Price), MIN(Price), MAX(Price) FROM lineitem WHERE Quantity > 25 GROUP BY CategoryID;", "Zero-copy pipelining to thread-private aggregators", "Parallel hash aggregation"),
        "Q9": ("TPC-H Q1 Full Pricing Summary", "SELECT SUM(Price * (1.0 - Discount) * Quantity) FROM lineitem;", "Hardware AVX2 Fused SIMD Arithmetic saturating memory bus", "Vectorized columnar execution"),
        "Q10": ("Single-Column Scalar Reduction", "SELECT SUM(Quantity) FROM lineitem WHERE CategoryID = 4;", "Direct OpenMP morsel reduction without runtime abstractions", "Columnar scalar reduction")
    }
    
    simd_arch = simd.get('arch', 'Unknown')
    simd_header = f"PQE Latency (SIMD {simd_arch})" if simd_arch != "NONE" else "PQE Latency (SIMD)"
    
    def ms(t):
        return f"{t:.2f} ms" if t is not None else "n/a"

    rows_html = ""
    pqe_wins = 0
    compared = 0
    for i in range(1, 11):
        q = f"Q{i}"
        # A query missing from the engine output is an error, never a 0 ms win.
        pqe_t = pqe.get(q)
        duck_t = duck.get(q)
        simd_t = simd.get(q, None)
        
        desc, sql, pqe_win, duck_win = queries.get(q, ("Unknown", "", "Compiled performance", "Vectorized performance"))
        
        # Best of PQE's two full-query variants (scalar-parallel and SIMD).
        pqe_times = [t for t in (pqe_t, simd_t) if t is not None]
        best_pqe = min(pqe_times) if pqe_times else None
        
        if q in METADATA_QUERIES:
            winner = "-"
            speedup_text = "metadata, not compared"
        elif best_pqe is None or duck_t is None:
            winner = "-"
            speedup_text = "n/a (missing result)"
        elif best_pqe < duck_t:
            winner = "PQE Engine"
            speedup = duck_t / max(best_pqe, 0.001)
            speedup_text = f"{speedup:.2f}x Faster"
        else:
            winner = "DuckDB"
            speedup = best_pqe / max(duck_t, 0.001)
            speedup_text = f"{speedup:.2f}x Faster"
            
        if winner in ("PQE Engine", "DuckDB"):
            compared += 1
            pqe_wins += winner == "PQE Engine"
        reason = pqe_win if winner == "PQE Engine" else duck_win if winner == "DuckDB" else "-"
            
        if winner == "PQE Engine":
            winner_badge = f'<span class="bg-blue-900 text-blue-300 py-1 px-3 rounded-full text-xs font-bold">{winner}</span>'
        elif winner == "DuckDB":
            winner_badge = f'<span class="bg-yellow-900 text-yellow-300 py-1 px-3 rounded-full text-xs font-bold">{winner}</span>'
        else:
            winner_badge = '<span class="text-gray-600">-</span>'
        
        simd_text = f'<span class="text-purple-400 font-mono font-bold">{simd_t:.2f} ms</span>' if simd_t is not None else '<span class="text-gray-600">-</span>'
            
        rows_html += f"""
        <tr class="border-b border-gray-700 hover:bg-gray-800 transition" title="{sql}">
            <td class="py-4 px-6 font-medium text-white underline decoration-dotted cursor-help">{q}</td>
            <td class="py-4 px-6 text-gray-300">{desc}</td>
            <td class="py-4 px-6 text-emerald-400 font-mono font-semibold">{ms(pqe_t)}</td>
            <td class="py-4 px-6 bg-gray-900/50">{simd_text}</td>
            <td class="py-4 px-6 text-amber-400 font-mono">{ms(duck_t)}</td>
            <td class="py-4 px-6">{winner_badge}</td>
            <td class="py-4 px-6 font-bold text-white">{speedup_text}</td>
            <td class="py-4 px-6 text-xs text-gray-400 italic">{reason}</td>
        </tr>
        """
        
    sample_html = ""
    if header and sample_records:
        tpch_labels = ["OrderKey (TxID)", "PartKey (CustID)", "Quantity (l_qty)", "ExtPrice (l_price)", "Discount (l_disc)", "Line# (CatID)", "ShipMode (Region)"]
        sample_html += f'<div class="overflow-x-auto"><table class="w-full text-left text-xs mt-3 text-gray-300 border border-gray-700 rounded-lg">'
        # Cells are built outside the f-strings: nested same-quote f-strings
        # with backslashes need Python 3.12 (PEP 701); README supports 3.10.
        header_cells = "".join("<th class='py-2 px-3'>" + l + "</th>" for l in tpch_labels[:len(header)])
        sample_html += f'<thead class="bg-gray-800 text-gray-200"><tr>{header_cells}</tr></thead><tbody>'
        for rec in sample_records:
            row_cells = "".join("<td class='py-1.5 px-3'>" + r + "</td>" for r in rec)
            sample_html += f'<tr class="border-b border-gray-800 hover:bg-gray-800/40 font-mono">{row_cells}</tr>'
        sample_html += f'</tbody></table></div>'
        
    run_timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    os_info = f"{platform.system()} {platform.release()} ({platform.machine()})"
    py_ver = platform.python_version()
    db_ver = duckdb.__version__
        
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>TPC-H Benchmark: PQE vs DuckDB</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <style>
        body {{ background-color: #0b0f19; color: #e2e8f0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
    </style>
</head>
<body class="p-8">
    <div class="max-w-7xl mx-auto space-y-8">
        <!-- Header -->
        <div class="flex items-center justify-between border-b border-gray-800 pb-6">
            <div>
                <div class="flex items-center space-x-3">
                    <span class="bg-emerald-500/20 text-emerald-400 border border-emerald-500/30 px-3 py-1 rounded-full text-xs font-semibold uppercase tracking-wider">TPC-H lineitem data, single-table queries</span>
                    <span class="bg-purple-500/20 text-purple-400 border border-purple-500/30 px-3 py-1 rounded-full text-xs font-semibold uppercase tracking-wider">AVX2 SIMD Accelerated</span>
                </div>
                <h1 class="text-4xl font-black text-transparent bg-clip-text bg-gradient-to-r from-blue-400 via-emerald-400 to-purple-400 mt-2">
                    TPC-H Benchmark Shootout
                </h1>
                <p class="text-gray-400 text-sm mt-1">
                    Evaluating <span class="text-white font-medium">Parallel Query Execution Engine (PQE)</span> against <span class="text-white font-medium">DuckDB</span> on standard decision support lineitem workloads.
                </p>
            </div>
            <div class="text-right text-xs text-gray-500 space-y-1">
                <p>Run Time: <span class="text-gray-300 font-mono">{run_timestamp}</span></p>
                <p>Platform: <span class="text-gray-300 font-mono">{os_info}</span></p>
                <p>DuckDB: <span class="text-gray-300 font-mono">v{db_ver}</span></p>
            </div>
        </div>

        <!-- Metric Cards -->
        <div class="grid grid-cols-1 md:grid-cols-4 gap-4">
            <div class="bg-gray-900/80 border border-gray-800 p-5 rounded-xl shadow-lg">
                <div class="text-xs uppercase text-gray-500 font-semibold tracking-wider">Benchmark Standard</div>
                <div class="text-2xl font-black text-emerald-400 mt-1">TPC-H (lineitem)</div>
                <div class="text-xs text-gray-400 mt-1">{os.path.basename(data_path)}</div>
            </div>
            <div class="bg-gray-900/80 border border-gray-800 p-5 rounded-xl shadow-lg">
                <div class="text-xs uppercase text-gray-500 font-semibold tracking-wider">Dataset Records</div>
                <div class="text-2xl font-black text-blue-400 mt-1">{total_records:,}</div>
                <div class="text-xs text-gray-400 mt-1">Zero-copy mmap ingestion</div>
            </div>
            <div class="bg-gray-900/80 border border-gray-800 p-5 rounded-xl shadow-lg">
                <div class="text-xs uppercase text-gray-500 font-semibold tracking-wider">Hardware Threads</div>
                <div class="text-2xl font-black text-amber-400 mt-1">{threads} Threads</div>
                <div class="text-xs text-gray-400 mt-1">Morsel chunking (100k rows)</div>
            </div>
            <div class="bg-gray-900/80 border border-gray-800 p-5 rounded-xl shadow-lg">
                <div class="text-xs uppercase text-gray-500 font-semibold tracking-wider">Hardware SIMD Vector</div>
                <div class="text-2xl font-black text-purple-400 mt-1">{simd_arch}</div>
                <div class="text-xs text-gray-400 mt-1">256-bit Vector Intrinsics</div>
            </div>
        </div>

        <!-- Benchmark Comparison Table -->
        <div class="bg-gray-900/80 border border-gray-800 rounded-xl overflow-hidden shadow-2xl">
            <div class="p-5 border-b border-gray-800 flex items-center justify-between">
                <div>
                    <h2 class="text-lg font-bold text-white">Analytical Query Latency Comparison</h2>
                    <p class="text-xs text-gray-400 mt-0.5">PQE wins {pqe_wins} of {compared} compared queries. Hover over any query ID to inspect its SQL.</p>
                </div>
                <div class="flex items-center space-x-2 text-xs text-gray-400">
                    <span class="inline-block w-2.5 h-2.5 rounded-full bg-emerald-400"></span> <span>PQE (Multi-Core)</span>
                    <span class="inline-block w-2.5 h-2.5 rounded-full bg-purple-400 ml-2"></span> <span>PQE (SIMD)</span>
                    <span class="inline-block w-2.5 h-2.5 rounded-full bg-amber-400 ml-2"></span> <span>DuckDB</span>
                </div>
            </div>
            <div class="overflow-x-auto">
                <table class="w-full text-left border-collapse">
                    <thead class="bg-gray-800/60 text-gray-400 text-xs uppercase tracking-wider border-b border-gray-700">
                        <tr>
                            <th class="py-3.5 px-6">Query</th>
                            <th class="py-3.5 px-6">Description</th>
                            <th class="py-3.5 px-6 text-emerald-400">PQE (TN={threads})</th>
                            <th class="py-3.5 px-6 text-purple-400 bg-gray-900/40">{simd_header}</th>
                            <th class="py-3.5 px-6 text-amber-400">DuckDB (TN={threads})</th>
                            <th class="py-3.5 px-6">Winner</th>
                            <th class="py-3.5 px-6">Speedup</th>
                            <th class="py-3.5 px-6">Architectural Rationale</th>
                        </tr>
                    </thead>
                    <tbody class="divide-y divide-gray-800 text-sm">
                        {rows_html}
                    </tbody>
                </table>
            </div>
        </div>

        <!-- Sample Records Preview -->
        <div class="bg-gray-900/80 border border-gray-800 p-5 rounded-xl shadow-lg">
            <h3 class="text-sm font-bold text-gray-200">TPC-H Lineitem Ingestion Sample (First 5 Rows)</h3>
            <p class="text-xs text-gray-400 mt-0.5">Ingested via Win32/POSIX memory-mapped files and parsed into cache-aligned columnar memory buffers.</p>
            {sample_html}
        </div>

        <!-- Methodology -->
        <div class="text-xs text-gray-400 bg-gray-900/40 border border-gray-800 p-5 rounded-xl space-y-1">
            <h4 class="font-bold text-gray-200 mb-1">Methodology</h4>
            <p>Both engines use {threads} threads. Every latency is the median of {repeat} timed runs after one untimed warm-up run, with the data already in memory (CSV loading is not timed).</p>
            <p>Each PQE time covers the whole query, filter included; the PQE winner column uses the faster of PQE's scalar-parallel and SIMD variants.</p>
            <p>Q1 is answered from row-count metadata by both engines and is not compared. On Q2, PQE materialises a selection vector of matching row IDs while DuckDB only counts them.</p>
            <p>PQE stores Price and Discount as 32-bit floats and sums in double precision; DuckDB auto-detects the CSV columns (DOUBLE).</p>
        </div>
    </div>
</body>
</html>
"""
    with open(output_html, "w", encoding="utf-8") as f:
        f.write(html)
        
    print(f"[SUCCESS] Dashboard written to {output_html}")
    try:
        webbrowser.open('file://' + os.path.realpath(output_html))
    except Exception:
        pass

def main():
    parser = argparse.ArgumentParser(description="Run TPC-H benchmarks comparing PQE vs DuckDB.")
    parser.add_argument("--data", type=str, default="data/tpch/lineitem_sf1.csv", help="Path to TPC-H lineitem CSV")
    parser.add_argument("--threads", type=int, default=4, help="Number of worker threads")
    parser.add_argument("--sf", type=float, default=1.0, help="TPC-H scale factor if generation is needed")
    parser.add_argument("--out", type=str, default="benchmark_dashboard.html", help="Output HTML report")
    parser.add_argument("--exe", type=str, default=None, help="Path to pqe_engine (default: search build/bin)")
    parser.add_argument("--repeat", type=int, default=5, help="Timed runs per query for both engines; the median is reported")
    args = parser.parse_args()
    exe_path = find_engine(args.exe)
    
    # Auto-generate if missing
    if not os.path.exists(args.data):
        print(f"Dataset '{args.data}' not found! Generating official TPC-H SF={args.sf} dataset...")
        from generate_tpch_data import generate_tpch_dataset
        generate_tpch_dataset(scale_factor=args.sf, output_path=args.data)
        
    pqe, simd = run_pqe(args.data, args.threads, exe_path, args.repeat)
    if not pqe:
        print("Failed to run PQE Engine benchmark.")
        sys.exit(1)
        
    print(f"Running DuckDB baseline on {args.threads} threads...")
    duck = run_duckdb(args.data, args.threads, repeat=args.repeat)
    
    generate_html(pqe, duck, simd, args.data, args.threads, args.repeat, args.out)

if __name__ == "__main__":
    main()
