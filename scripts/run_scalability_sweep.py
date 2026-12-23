#!/usr/bin/env python3
"""
Multi-Thread Scalability & Parallel Efficiency Profiler for PQE Engine.
Runs systematic sweeps across thread counts (1, 2, 4, 8) on TPC-H workloads,
calculates Amdahl's Law coefficients, parallel efficiency, and generates
interactive charts in an HTML dashboard.
"""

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
import json

from pqe_common import find_engine, run_duckdb, METADATA_QUERIES

MORSEL_SIZE = None  # set from --morsel-size in main()

def run_pqe_for_threads(exe_path, data_path, threads, repeat):
    cmd = [exe_path, "--data", data_path, "--threads", str(threads), "--repeat", str(repeat)]
    if MORSEL_SIZE is not None:
        cmd += ["--morsel-size", str(MORSEL_SIZE)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Error executing PQE on {threads} threads:")
        print(result.stderr)
        return None, None, None, None

    output = result.stdout
    seq_times = {}
    par_times = {}
    simd_times = {}
    par_cycles = {}
    seq_cycles = {}
    
    current_q = None
    is_simd = False

    for line in output.split('\n'):
        if "[TELEMETRY - T1]" in line:
            match = re.search(r'(Q\d+):', line)
            if match:
                current_q = match.group(1)
        elif "-> Latency:" in line and current_q:
            match = re.search(r'([\d\.]+)\s+ms', line)
            if match:
                seq_times[current_q] = float(match.group(1))
        elif "-> CPU Cycles:" in line and current_q and current_q not in seq_cycles:
            match = re.search(r'CPU Cycles:\s+(\d+)', line)
            if match:
                seq_cycles[current_q] = int(match.group(1))

        elif "[TELEMETRY - PARALLEL SPEEDUP]" in line:
            is_simd = False
            match = re.search(r'(Q\d+):', line)
            if match:
                current_q = match.group(1)
        elif "[TELEMETRY - SIMD SPEEDUP" in line:
            is_simd = True
            match = re.search(r'(Q\d+):', line)
            if match:
                current_q = match.group(1)
            match_time = re.search(r'([\d\.]+)\s+ms', line)
            if match_time and current_q:
                simd_times[current_q] = float(match_time.group(1))
        elif "-> Par Time (TN):" in line and current_q and not is_simd:
            match = re.search(r'([\d\.]+)\s+ms', line)
            if match:
                par_times[current_q] = float(match.group(1))
        elif "-> Par Cycles:" in line and current_q and not is_simd:
            match = re.search(r'Par Cycles:\s+(\d+)', line)
            if match:
                par_cycles[current_q] = int(match.group(1))

    return seq_times, par_times, simd_times, par_cycles

def estimate_amdahl_p(t1, tn, n):
    """Parallel fraction p from Amdahl's law, S_N = T1/TN = 1 / ((1-p) + p/N)
    => p = (1 - TN/T1) / (1 - 1/N). Clamped to [0, 0.999]."""
    if n <= 1 or t1 <= 0.001 or tn <= 0:
        return 0.0
    p = (1.0 - tn / t1) / (1.0 - 1.0 / n)
    return max(0.0, min(0.999, p))

def generate_scalability_dashboard(sweep_data, thread_list, base_t, morsel_size, output_file="scalability_dashboard.html"):
    print("Generating Scalability & Parallel Efficiency Dashboard...")
    
    top_t = max(thread_list)
    scan_queries = [f"Q{i}" for i in range(1, 11) if f"Q{i}" not in METADATA_QUERIES]

    # Average speedup per thread count over the queries that scan data
    # (metadata-only queries have no meaningful speedup).
    avg_speedups = []
    avg_efficiencies = []
    ideal_speedups = [float(t) / base_t for t in thread_list]
    
    for t in thread_list:
        vals = [sweep_data[t]["speedups"][q] for q in scan_queries if q in sweep_data[t]["speedups"]]
        avg_s = sum(vals) / max(len(vals), 1)
        avg_speedups.append(round(avg_s, 2))
        avg_efficiencies.append(round((avg_s / (t / base_t)) * 100.0, 1))

    # Overall Amdahl estimation from total scan-query time at base_t and top_t
    def total(t):
        return sum(sweep_data[t]["pqe_par"].get(q, 0.0) for q in scan_queries)
    overall_p = estimate_amdahl_p(total(base_t), total(top_t), top_t / base_t)
    seq_fraction_pct = (1.0 - overall_p) * 100.0
    amdahl_curve = []
    for t in thread_list:
        pred_s = 1.0 / ((1.0 - overall_p) + (overall_p / (t / base_t)))
        amdahl_curve.append(round(pred_s, 2))

    # Build query detail table rows
    query_names = {
        "Q1": "COUNT(*) (row-count metadata, no scan)",
        "Q2": "Dense Filter (Qty > 25 & Line# = 2)",
        "Q3": "Filter + Multi-Metric Agg",
        "Q4": "Hash GROUP BY Line# (Direct Array)",
        "Q5": "TPC-H Q1 Net Sales (Filtered)",
        "Q6": "High-Selectivity Filter (Qty > 45)",
        "Q7": "Multi-Predicate + Price Agg",
        "Q8": "Filtered Hash GROUP BY",
        "Q9": "TPC-H Q1 Full Pricing Summary",
        "Q10": "Fused Scalar Reduction (Line# = 4)"
    }

    def ms(t):
        return f"{t:.2f} ms" if t is not None else "n/a"

    table_rows = ""
    pqe_wins = 0
    compared = 0
    peak_q, peak_s = None, 0.0
    for i in range(1, 11):
        q = f"Q{i}"
        is_meta = q in METADATA_QUERIES
        times = [sweep_data[t]["pqe_par"].get(q) for t in thread_list]
        t_base, t_top = times[0], times[-1]
        simd_top = sweep_data[top_t]["pqe_simd"].get(q)
        duck_top = sweep_data[top_t]["duck"].get(q)
        s_top = sweep_data[top_t]["speedups"].get(q)

        if is_meta or s_top is None:
            speed_txt = eff_txt = p_txt = "-"
        else:
            speed_txt = f"{s_top:.2f}x"
            eff_txt = f"{s_top / (top_t / base_t) * 100.0:.1f}%"
            p_txt = f"{estimate_amdahl_p(t_base, t_top, top_t / base_t) * 100.0:.1f}%"
            if s_top > peak_s:
                peak_q, peak_s = q, s_top

        pqe_times = [t for t in (t_top, simd_top) if t is not None]
        if is_meta or not pqe_times or duck_top is None:
            winner, w_class = "-", "text-gray-500"
        else:
            winner = "PQE Engine" if min(pqe_times) <= duck_top else "DuckDB"
            w_class = "text-emerald-400 font-bold" if winner == "PQE Engine" else "text-amber-400 font-bold"
            compared += 1
            pqe_wins += winner == "PQE Engine"

        time_cells = "".join(
            f'<td class="py-3 px-4 {"text-emerald-400 font-bold" if t == top_t else "text-gray-400"}">{ms(v)}</td>'
            for t, v in zip(thread_list, times))

        table_rows += f"""
        <tr class="border-b border-gray-800 hover:bg-gray-800/40 font-mono text-xs">
            <td class="py-3 px-4 font-bold text-white">{q}</td>
            <td class="py-3 px-4 text-gray-300 font-sans text-left">{query_names.get(q, '')}</td>
            {time_cells}
            <td class="py-3 px-4 text-purple-400 font-bold">{ms(simd_top) if simd_top is not None else "-"}</td>
            <td class="py-3 px-4 text-amber-400">{ms(duck_top)}</td>
            <td class="py-3 px-4 text-blue-400 font-bold">{speed_txt}</td>
            <td class="py-3 px-4 text-gray-300">{eff_txt}</td>
            <td class="py-3 px-4 text-gray-300">{p_txt}</td>
            <td class="py-3 px-4 {w_class} font-sans">{winner}</td>
        </tr>
        """
    thread_headers = "".join(
        f'<th class="py-3 px-4{" text-emerald-400" if t == top_t else ""}">{t}T</th>' for t in thread_list)
    threads_txt = ", ".join(str(t) for t in thread_list)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>PQE Multi-Thread Scalability & Parallel Efficiency</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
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
                    <span class="bg-blue-500/20 text-blue-400 border border-blue-500/30 px-3 py-1 rounded-full text-xs font-semibold uppercase tracking-wider">Strong scaling, T1 = same code on {base_t} thread(s)</span>
                </div>
                <h1 class="text-4xl font-black text-transparent bg-clip-text bg-gradient-to-r from-blue-400 via-indigo-400 to-emerald-400 mt-2">
                    Multi-Core CPU Scalability & Efficiency Sweep
                </h1>
                <p class="text-gray-400 text-sm mt-1">
                    Intra-operator scaling across <span class="text-white font-medium">{threads_txt} threads</span> on TPC-H lineitem data (single-table queries).
                </p>
            </div>
            <div class="text-right text-xs text-gray-500 space-y-1">
                <p>Platform: <span class="text-gray-300 font-mono">{platform.system()} {platform.release()} ({platform.machine()})</span></p>
                <p>Morsel Size: <span class="text-gray-300 font-mono">{morsel_size:,} rows</span></p>
                <p>Estimated Parallel Fraction (P): <span class="text-emerald-400 font-mono font-bold">{overall_p*100.0:.1f}%</span></p>
            </div>
        </div>

        <!-- Metric KPI Cards -->
        <div class="grid grid-cols-1 md:grid-cols-4 gap-4">
            <div class="bg-gray-900/80 border border-gray-800 p-5 rounded-xl shadow-lg">
                <div class="text-xs uppercase text-gray-500 font-semibold tracking-wider">Parallelizable Fraction (p)</div>
                <div class="text-2xl font-black text-emerald-400 mt-1">{overall_p*100.0:.1f}%</div>
                <div class="text-xs text-gray-400 mt-1">Fitted via Amdahl's Law model</div>
            </div>
            <div class="bg-gray-900/80 border border-gray-800 p-5 rounded-xl shadow-lg">
                <div class="text-xs uppercase text-gray-500 font-semibold tracking-wider">Peak Parallel Speedup ({top_t}T)</div>
                <div class="text-2xl font-black text-blue-400 mt-1">{peak_s:.2f}x</div>
                <div class="text-xs text-gray-400 mt-1">Observed on {peak_q or "-"}</div>
            </div>
            <div class="bg-gray-900/80 border border-gray-800 p-5 rounded-xl shadow-lg">
                <div class="text-xs uppercase text-gray-500 font-semibold tracking-wider">{top_t}-Thread Avg Efficiency</div>
                <div class="text-2xl font-black text-amber-400 mt-1">{avg_efficiencies[-1]:.1f}%</div>
                <div class="text-xs text-gray-400 mt-1">E = (S_N / N) * 100%</div>
            </div>
            <div class="bg-gray-900/80 border border-gray-800 p-5 rounded-xl shadow-lg">
                <div class="text-xs uppercase text-gray-500 font-semibold tracking-wider">PQE vs DuckDB ({top_t}T each)</div>
                <div class="text-2xl font-black text-purple-400 mt-1">{pqe_wins} / {compared} Wins</div>
                <div class="text-xs text-gray-400 mt-1">Median latencies, metadata queries excluded</div>
            </div>
        </div>

        <!-- Interactive Scalability Charts -->
        <div class="grid grid-cols-1 md:grid-cols-2 gap-6">
            <!-- Speedup Chart -->
            <div class="bg-gray-900/80 border border-gray-800 p-5 rounded-xl shadow-lg">
                <h3 class="text-sm font-bold text-gray-200 mb-1">Strong Scaling: Speedup (S_N) vs Thread Count (N)</h3>
                <p class="text-xs text-gray-500 mb-4">Comparing measured PQE multi-core speedup against Linear Ideal (y=x) and Amdahl's Model.</p>
                <div class="relative h-64">
                    <canvas id="speedupChart"></canvas>
                </div>
            </div>

            <!-- Parallel Efficiency Chart -->
            <div class="bg-gray-900/80 border border-gray-800 p-5 rounded-xl shadow-lg">
                <h3 class="text-sm font-bold text-gray-200 mb-1">Parallel Efficiency (E_N) Drop-off Curve</h3>
                <p class="text-xs text-gray-500 mb-4">Measures multi-core scaling efficiency and synchronization overhead as thread count increases.</p>
                <div class="relative h-64">
                    <canvas id="efficiencyChart"></canvas>
                </div>
            </div>
        </div>

        <!-- Comprehensive Query Breakdown Table -->
        <div class="bg-gray-900/80 border border-gray-800 rounded-xl overflow-hidden shadow-2xl">
            <div class="p-5 border-b border-gray-800 flex items-center justify-between">
                <div>
                    <h2 class="text-lg font-bold text-white">Full Analytical Query Scalability Sweep</h2>
                    <p class="text-xs text-gray-400 mt-0.5">Median latency per thread count, SIMD variant and DuckDB at {top_t} threads.</p>
                </div>
            </div>
            <div class="overflow-x-auto">
                <table class="w-full text-center border-collapse">
                    <thead class="bg-gray-800/60 text-gray-400 text-xs uppercase tracking-wider border-b border-gray-700">
                        <tr>
                            <th class="py-3 px-4">Q#</th>
                            <th class="py-3 px-4 text-left">Query Description</th>
                            {thread_headers}
                            <th class="py-3 px-4 text-purple-400">{top_t}T (SIMD)</th>
                            <th class="py-3 px-4 text-amber-400">DuckDB ({top_t}T)</th>
                            <th class="py-3 px-4 text-blue-400">Speedup</th>
                            <th class="py-3 px-4">Efficiency</th>
                            <th class="py-3 px-4">Parallel % (p)</th>
                            <th class="py-3 px-4">Winner</th>
                        </tr>
                    </thead>
                    <tbody class="divide-y divide-gray-800">
                        {table_rows}
                    </tbody>
                </table>
            </div>
        </div>

        <!-- Academic Architectural Discussion -->
        <div class="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs text-gray-400 bg-gray-900/40 border border-gray-800 p-5 rounded-xl">
            <div>
                <h4 class="font-bold text-gray-200 mb-1">1. Morsel-Driven Dynamic Load Balancing</h4>
                <p>Rows are split into {morsel_size:,}-row morsels that threads claim dynamically from a shared atomic counter, so faster cores take more work and stragglers are limited to one morsel.</p>
            </div>
            <div>
                <h4 class="font-bold text-gray-200 mb-1">2. Amdahl's Law & Synchronization Overhead</h4>
                <p>Sequential thread-merge steps (such as combining thread-local accumulators) introduce a tiny sequential fraction (1-p ≈ {seq_fraction_pct:.1f}%). As predicted by Amdahl's law, this governs the theoretical upper bound on speedup.</p>
            </div>
            <div>
                <h4 class="font-bold text-gray-200 mb-1">3. Memory Bus Saturation (DDR Bandwidth)</h4>
                <p>Simple full-table reductions (Q9, Q10) move little computation per byte, so their speedup is expected to flatten as memory bandwidth, not core count, becomes the limit. Confirming this needs hardware counters (e.g. perf/uProf), which this dashboard does not collect.</p>
            </div>
        </div>
    </div>

    <!-- Chart.js Script -->
    <script>
        const ctxSpeedup = document.getElementById('speedupChart').getContext('2d');
        new Chart(ctxSpeedup, {{
            type: 'line',
            data: {{
                labels: {json.dumps([f"{t} Threads" for t in thread_list])},
                datasets: [
                    {{
                        label: 'Measured PQE Speedup',
                        data: {json.dumps(avg_speedups)},
                        borderColor: '#38bdf8',
                        backgroundColor: '#38bdf8',
                        borderWidth: 3,
                        pointRadius: 5,
                        tension: 0.2
                    }},
                    {{
                        label: "Amdahl's Model (p={overall_p*100.0:.1f}%)",
                        data: {json.dumps(amdahl_curve)},
                        borderColor: '#10b981',
                        borderDash: [5, 5],
                        borderWidth: 2,
                        pointRadius: 4,
                        fill: false
                    }},
                    {{
                        label: 'Linear Ideal (S=N)',
                        data: {json.dumps(ideal_speedups)},
                        borderColor: '#64748b',
                        borderDash: [2, 2],
                        borderWidth: 1.5,
                        pointRadius: 0,
                        fill: false
                    }}
                ]
            }},
            options: {{
                responsive: true,
                maintainAspectRatio: false,
                plugins: {{
                    legend: {{ labels: {{ color: '#94a3b8', font: {{ size: 11 }} }} }}
                }},
                scales: {{
                    x: {{ ticks: {{ color: '#94a3b8' }}, grid: {{ color: '#1e293b' }} }},
                    y: {{ 
                        beginAtZero: true, 
                        suggestedMax: {top_t / base_t + 0.5},
                        ticks: {{ color: '#94a3b8' }}, 
                        grid: {{ color: '#1e293b' }},
                        title: {{ display: true, text: 'Speedup Factor (S_N)', color: '#94a3b8' }}
                    }}
                }}
            }}
        }});

        const ctxEff = document.getElementById('efficiencyChart').getContext('2d');
        new Chart(ctxEff, {{
            type: 'bar',
            data: {{
                labels: {json.dumps([f"{t}T" for t in thread_list])},
                datasets: [{{
                    label: 'Parallel Efficiency (E_N %)',
                    data: {json.dumps(avg_efficiencies)},
                    backgroundColor: ['#3b82f6', '#10b981', '#f59e0b', '#8b5cf6'],
                    borderRadius: 6
                }}]
            }},
            options: {{
                responsive: true,
                maintainAspectRatio: false,
                plugins: {{
                    legend: {{ labels: {{ color: '#94a3b8', font: {{ size: 11 }} }} }}
                }},
                scales: {{
                    x: {{ ticks: {{ color: '#94a3b8' }}, grid: {{ color: '#1e293b' }} }},
                    y: {{ 
                        beginAtZero: true, 
                        max: 120,
                        ticks: {{ color: '#94a3b8' }}, 
                        grid: {{ color: '#1e293b' }},
                        title: {{ display: true, text: 'Efficiency Percentage (%)', color: '#94a3b8' }}
                    }}
                }}
            }}
        }});
    </script>
</body>
</html>
"""
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[SUCCESS] Scalability dashboard saved to {output_file}")
    try:
        webbrowser.open('file://' + os.path.realpath(output_file))
    except Exception:
        pass

def main():
    parser = argparse.ArgumentParser(description="Multi-thread scalability and efficiency sweep.")
    parser.add_argument("--data", type=str, default="data/tpch/lineitem_sf1.csv", help="Path to TPC-H lineitem CSV")
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 2, 4, 8], help="List of thread counts to sweep")
    parser.add_argument("--out", type=str, default="scalability_dashboard.html", help="Output HTML report")
    parser.add_argument("--exe", type=str, default=None, help="Path to pqe_engine (default: search build/bin)")
    parser.add_argument("--repeat", type=int, default=5, help="Timed runs per query for both engines; the median is reported")
    parser.add_argument("--morsel-size", type=int, default=100000, help="Rows per morsel passed to the engine")
    args = parser.parse_args()
    args.threads = sorted(set(args.threads))
    global MORSEL_SIZE
    MORSEL_SIZE = args.morsel_size
    exe_path = find_engine(args.exe)

    print("===============================================================")
    print("  PQE Multi-Thread Scalability & Amdahl's Law Sweep Harness")
    print(f"  Target Dataset: {args.data}")
    print(f"  Thread Configurations: {args.threads}")
    print("===============================================================\n")

    sweep_data = {}

    for t in args.threads:
        print(f"--> [SWEEP] Executing PQE Engine with {t} thread(s)...")
        seq, par, simd, cycles = run_pqe_for_threads(exe_path, args.data, t, args.repeat)
        if par is None:
            sys.exit(f"Error: PQE run with {t} thread(s) failed; no dashboard written.")
        
        print(f"--> [SWEEP] Executing DuckDB baseline with {t} thread(s)...")
        duck = run_duckdb(args.data, t, repeat=args.repeat)

        sweep_data[t] = {
            "pqe_seq": seq,
            "pqe_par": par,
            "pqe_simd": simd,
            "pqe_cycles": cycles,
            "duck": duck,
            "speedups": {}
        }

    # Calculate true Strong Scaling Speedup S_N = T_1(par) / T_N(par)
    # Baseline is the smallest thread count swept (1 unless --threads omits it).
    base_t = args.threads[0]
    t1_par = sweep_data[base_t]["pqe_par"]
    for t in args.threads:
        speedups = {}
        for q, tn in sweep_data[t]["pqe_par"].items():
            t1 = t1_par.get(q)
            if q in METADATA_QUERIES or t1 is None or t1 <= 0 or tn <= 0:
                continue
            speedups[q] = t1 / tn
        sweep_data[t]["speedups"] = speedups

    # Generate interactive HTML dashboard
    generate_scalability_dashboard(sweep_data, args.threads, base_t, args.morsel_size, args.out)

if __name__ == "__main__":
    main()
