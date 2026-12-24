# Parallel Query Execution Engine (PQE) for Analytical Workloads

A high-performance, lightweight analytical database query engine developed in **Modern C++ (C++20)**. The engine addresses memory wall bottlenecks and CPU core underutilization by implementing **intra-operator multi-core CPU parallelism** using **morsel-driven dynamic scheduling** (OpenMP), **zero-copy memory-mapped file ingestion (POSIX mmap / Win32 MapViewOfFile)**, **cache-friendly contiguous columnar memory layouts (`std::vector<T>`)**, and **dynamic SIMD vectorization (AVX2 & ARM NEON)**.

---

## Directory Architecture

```text
Parallel Query Execution Engine/
├── .gitignore
├── CMakeLists.txt
├── architecture_blueprint.md
├── CHANGELOG.md
├── README.md
│
├── data/
│   └── sample/
│       └── sales_250k.csv
│
├── include/
│   ├── core/
│   │   └── app_config.hpp
│   └── pqe/
│       ├── common/
│       │   └── types.hpp
│       ├── layer1_storage/
│       │   ├── columnar_table.hpp
│       │   ├── mmap_reader.hpp
│       │   └── morsel_allocator.hpp
│       ├── layer3_execution/
│       │   └── sequential/
│       │       ├── seq_aggregator.hpp
│       │       ├── seq_filter.hpp
│       │       ├── seq_group_by.hpp
│       │       └── seq_scan.hpp
│       └── layer5_telemetry/
│           └── telemetry.hpp
│
├── scripts/
│   └── generate_sales_data.py
│
└── src/
    ├── main.cpp
    ├── layer1_storage/
    │   ├── columnar_table.cpp
    │   ├── mmap_reader.cpp
    │   └── morsel_allocator.cpp
    └── layer3_execution/
        └── sequential/
            ├── seq_aggregator.cpp
            ├── seq_filter.cpp
            ├── seq_group_by.cpp
            └── seq_scan.cpp
```

---

## File Component Inventory

| File Path | Core Language/Tech | Purpose & Component Responsibility |
| :--- | :--- | :--- |
| `CMakeLists.txt` | CMake (v3.20+) | Project build manifest orchestrating C++20 standard, compiler warning flags, OpenMP package discovery, static library `pqe_storage`, and runtime executable targets. |
| `architecture_blueprint.md` | Markdown / Mermaid | Technical architecture specification covering the 5-layer design, system topology, microservice breakdown, zero-copy IPC, and development roadmap. |
| `.gitignore` | Git Ignore Rules | Rules preventing build artifacts (`build/`, `bin/`, `lib/`), compiled objects (`*.o`, `*.obj`), precompiled headers, and local IDE metadata from being tracked. |
| `data/sample/sales_250k.csv` | CSV (Structured Data) | Synthetic 250,000-row transactional sales dataset (8.69 MB) adhering to the 7-column OLAP schema for testing and benchmarking. |
| `scripts/generate_sales_data.py` | Python 3 | High-throughput synthetic sales data generator producing 1M–10M+ rows with deterministic seeding, chunked batch writing, and runtime progress statistics. |
| `include/core/app_config.hpp` | C++20 Header | Application-level configuration structures, semantic versioning representation, and runtime environment constants. |
| `include/pqe/common/types.hpp` | C++20 Header | Fundamental engine primitives, type aliases (`row_id_t`, `morsel_id_t`), `MorselDesc` chunk definitions, and structured `SalesRecordView` definitions. |
| `include/pqe/layer1_storage/mmap_reader.hpp` | C++20 Header | RAII abstraction interface for zero-copy memory-mapped file access and kernel cache prefetch advice. |
| `src/layer1_storage/mmap_reader.cpp` | C++20 Source | Cross-platform virtual memory mapping implementation switching between POSIX `mmap()`/`munmap()` on Unix and Win32 `MapViewOfFile()` on Windows. |
| `include/pqe/layer1_storage/columnar_table.hpp` | C++20 Header | Declaration of the in-memory columnar storage buffer storing numeric and string columns in contiguous vectors for L1/L2 cache prefetching. |
| `src/layer1_storage/columnar_table.cpp` | C++20 Source | High-speed, zero-copy CSV parsing implementation converting raw byte buffers into typed columnar arrays using `std::from_chars`. |
| `include/pqe/layer1_storage/morsel_allocator.hpp` | C++20 Header | Interface for the morsel partitioning engine providing thread-safe lock-free atomic chunk dispatching (`100,000` rows/chunk). |
| `src/layer1_storage/morsel_allocator.cpp` | C++20 Source | Implementation of dataset chunking, boundary calculation, and lock-free cursor retrieval (`std::atomic<size_t>::fetch_add`). |
| `include/pqe/layer3_execution/sequential/seq_scan.hpp` | C++20 Header | Single-threaded linear iterator traversing contiguous columnar memory vectors across entire tables or bounded morsels. |
| `src/layer3_execution/sequential/seq_scan.cpp` | C++20 Source | Implementation of the sequential scan iterator and functional `for_each` row traversal. |
| `include/pqe/layer3_execution/sequential/seq_filter.hpp` | C++20 Header | Declarations for predicate filtering operations producing dense row selection vectors (`std::vector<row_id_t>`). |
| `src/layer3_execution/sequential/seq_filter.cpp` | C++20 Source | Optimized linear predicate evaluations for comparison operators (`Quantity > X`, `CategoryID == Y`, conjunctions). |
| `include/pqe/layer3_execution/sequential/seq_aggregator.hpp` | C++20 Header | Single-pass scalar aggregation declarations for `COUNT()`, `SUM()`, `AVG()`, `MIN()`, and `MAX()`. |
| `src/layer3_execution/sequential/seq_aggregator.cpp` | C++20 Source | Implementations of single-pass scalar metric accumulators with cache-conscious contiguous vector sweeps. |
| `include/pqe/layer3_execution/sequential/seq_group_by.hpp` | C++20 Header | Hash-based grouping declarations aggregating running metrics (`COUNT`, `SUM`, `AVG`, `MIN`, `MAX`) keyed on `CategoryID`. |
| `src/layer3_execution/sequential/seq_group_by.cpp` | C++20 Source | Hash aggregation implementation maintaining per-category metrics maps and sorted result rows. |
| `include/pqe/layer5_telemetry/telemetry.hpp` | C++20 Header | High-resolution scoped timer framework using `std::chrono` to record baseline $T_1$ latency and calculate row throughput. |
| `src/main.cpp` | C++20 Source | Application entrypoint orchestrating CLI argument parsing, mmap ingestion, columnar memory loading, baseline sequential query benchmarking ($T_1$), and morsel allocation diagnostics. |

---

## Execution & Deployment Guides

### 1. Environmental Prerequisites & Toolchain Verification

The engine is designed to be cross-platform and requires a modern C++ toolchain supporting **C++20** and **OpenMP**, along with **CMake (>= 3.20)** and **Python (>= 3.10)**. Additionally, for **Intel/AMD CPUs**, the build system automatically detects and enables **AVX2/AVX-512 SIMD vectorization** for accelerated analytical processing.

#### Cross-Platform Installation

**Windows** (via Winget and MSYS2):
```powershell
# Install CMake and Python
winget install Kitware.CMake
winget install Python.Python.3.11

# Install GCC (MinGW-w64) and Make via MSYS2
pacman -S mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-make
```

**Ubuntu / Debian Linux** (via apt):
```bash
sudo apt update
sudo apt install build-essential cmake python3 python3-pip libomp-dev
```

**macOS** (via Homebrew; builds have worked but macOS is not tested in CI):
```bash
brew install cmake python gcc libomp
```

**Verify Toolchain**:
```bash
cmake --version
g++ --version
python --version
```

### Python Dependencies

The data generation and benchmarking scripts require Python. The benchmark script uses `duckdb` to provide a baseline comparison.

```powershell
# Install the required Python packages
pip install duckdb
```

---

### 2. Synthetic Data Generation

Generate test datasets adhering to the 7-column schema (`TransactionID,CustomerID,Quantity,Price,Discount,CategoryID,StoreRegion`):

```powershell
# Generate standard 250,000-row test dataset (approx. ~8.7 MB)
python scripts/generate_sales_data.py --rows 250000 --out data/sample/sales_250k.csv

# Generate 1,000,000-row benchmark dataset (approx. ~35 MB)
python scripts/generate_sales_data.py --rows 1000000 --out data/sample/sales_1M.csv
```

---

### 3. Build & Compilation

Configure and build the project using CMake. The build system will detect OpenMP and compile the static library `pqe_storage` alongside the main engine executable `pqe_engine`. It adds `-mavx2` (GCC/Clang) or `/arch:AVX2` (MSVC) when the compiler supports it; on AArch64 the NEON path is used. Builds default to **Release** when no build type is given, and the engine prints its build type and warns if it is unoptimised.

**Windows (MinGW Makefiles)**:
```powershell
cmake -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

**Linux / macOS (Unix Makefiles)**:
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
# macOS with Homebrew libomp: add -DOpenMP_ROOT=$(brew --prefix libomp) to the first command
```

*Executable Output*: `build/bin/pqe_engine.exe` (or `build/bin/pqe_engine` on POSIX systems; `build/bin/Release/` with Visual Studio).

**Tests**: `ctest --test-dir build -C Release --output-on-failure` runs three suites: `correctness_test`, which checks every parallel and SIMD operator against the sequential reference on a synthetic 1M-row table at 1, 4 and 8 threads and several morsel sizes; `query_layer_test`, which checks the generic query engine against the same operators and a row-by-row reference; and `sql_test`, which checks the SQL front end. CI (`.github/workflows/ci.yml`) runs them on Linux x86-64 (AVX2), Linux ARM64 (NEON) and Windows MSVC (AVX2).

---

### 4. Running the Engine

Execute the query engine with configurable dataset paths, morsel chunk sizes, inspection flags, and thread counts:

```powershell
# Run with TPC-H SF 1.0 (6 Million rows) on 8 threads, median of 5 runs per query
.\build\bin\pqe_engine.exe --data data/tpch/lineitem_sf1.csv --threads 8 --repeat 5

# Display command-line options and usage parameters
.\build\bin\pqe_engine.exe --help
```

| Option | Meaning |
| :--- | :--- |
| `-d, --data <csv>` | Input file. Must have the header `TransactionID,CustomerID,Quantity,Price,Discount,CategoryID,StoreRegion`; other layouts and malformed rows are rejected. |
| `-t, --threads <n>` | Worker threads for the parallel queries (default 4). |
| `-m, --morsel-size <rows>` | Rows per morsel for every parallel operator (default 100000). |
| `-r, --repeat <n>` / `-w, --warmup <n>` | Timed runs per query (median reported, default 5) and untimed warm-up runs (default 1). |
| `-i, --inspect <n>` | Print the first n rows (default 5). |
| `--engine fused\|generic\|both` | `fused` (default): the hand-written kernels. `generic`: the vectorized query engine (below). `both`: run both and print generic/fused ratios. |
| `--vector-size <rows>` | Rows per vector in the generic engine, 1-65536 (default 2048). |
| `--no-dense-groups` | Generic GROUP BY always hashes keys (disables the direct-array path for small integer keys). |
| `--explain` | Print the generic engine's plan for each query. |
| `--sql "<query>"` | Run a SQL query (or several, separated by `;`) instead of the benchmark suite. |
| `--sql-file <file>` | Run the SQL queries in a file. |
| `--sql-format table\|tsv` | `table` (default), or `tsv`: all rows at full precision. |
| `--max-rows <n>` | Rows shown per query in table format (default 50). |
| `--no-queries` | Load the data only. |

In the parallel report, **T1 is the same parallel code run on one thread**, so speedup and efficiency measure thread scaling only. The scalar single-threaded reference (different algorithms: hash-map GROUP BY, non-SIMD filters) is printed as `Scalar Seq Ref`. Q1 is answered from the row count (no scan) and is excluded from comparisons.

#### Generic query engine

Besides the hand-written kernels, PQE has a small query engine: queries are built with a C++ API, bound and type-checked against the table schema, and run by a vectorized interpreter on the same morsel-driven OpenMP scheduler. Design: [`docs/design/query-layer.md`](docs/design/query-layer.md).

```cpp
using namespace pqe::query;
auto plan = QueryBuilder()
                .filter(col("Quantity") > 25)
                .group_by({col("CategoryID")})
                .aggregate({count_star(), sum(col("Quantity")), avg(col("Price"))})
                .order_by({asc("CategoryID")})
                .build();
auto result = pqe::execution::pipeline::run_query(plan, table);
std::cout << result.to_string();
```

- Filters: comparisons, `AND` / `OR` / `NOT`, arithmetic, `cast(...)`. Aggregates: `COUNT(*)`, `COUNT`, `SUM`, `MIN`, `MAX`, `AVG`; GROUP BY up to 4 integer keys; ORDER BY and LIMIT on the result.
- Each morsel is processed in vectors of 2048 rows (8 KiB per column, so it stays in L1). Type and operator dispatch happens once per vector, not per row.
- Results are deterministic: partial results are combined in morsel order, so floating-point sums are bit-identical at any thread count.
- `tests/query_layer_test.cpp` checks Q1-Q10 against the sequential operators, and random expressions and queries against a scalar reference.

#### SQL

```powershell
.\build\bin\pqe_engine.exe --data data/tpch/lineitem_sf1.csv --threads 8 --explain --sql "SELECT CategoryID, SUM(Price * (1 - Discount)) AS revenue FROM lineitem WHERE Quantity BETWEEN 10 AND 40 GROUP BY CategoryID HAVING COUNT(*) > 100000 ORDER BY revenue DESC"
```

A hand-written recursive-descent parser turns a single-table `SELECT` into the same plans the C++ API builds, so SQL runs on the generic engine.

- Supported: expressions in the SELECT list (also over aggregates), `WHERE`, `GROUP BY`, `HAVING`, `ORDER BY`, `LIMIT`, `BETWEEN`, `IN (list)`, and `CAST` to `DOUBLE`, `FLOAT` or `REAL`. `GROUP BY` and `ORDER BY` accept expressions, output names and positions.
- Not supported yet: joins, subqueries, `DISTINCT`, `OFFSET`, `NULL` literals and strings, so the `StoreRegion` column cannot be queried and `SELECT *` leaves it out.
- The table is called `lineitem` or `sales`. `Price` and `Discount` are stored as 32-bit floats; arithmetic is 64-bit. Integer arithmetic wraps on overflow, and comparisons with NaN follow IEEE 754.

`scripts/fuzz_duckdb.py` (needs `pip install duckdb`) generates random queries and checks that PQE and DuckDB give the same answers under several thread counts, vector sizes and morsel sizes. It also sends corrupted SQL to check that the parser reports errors instead of crashing.

```powershell
python scripts/fuzz_duckdb.py --queries 1000 --seed 1
```

`scripts/run_vector_size_sweep.py` measures the generic engine against the hand-written kernels across vector sizes. Results from one machine: [`docs/results/2026-12-23-vector-size-sweep.md`](docs/results/2026-12-23-vector-size-sweep.md).

---

### 5. Cleaning Build Artifacts

To remove compiled binaries and intermediate build state:

```powershell
# Remove build directory
Remove-Item -Recurse -Force build
```

---

### 6. Benchmark Against DuckDB

The benchmark runs ten single-table queries over the TPC-H `lineitem` table (generated with DuckDB's `dbgen`). It is not a TPC-H benchmark run: TPC-H's 22 queries involve joins, which PQE does not implement.

```powershell
# 1. Clone the repository
git clone <repository_url>
cd "Parallel Query Execution Engine"

# 2. Build the project in Release mode
cmake -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release

# 3. Generate official TPC-H Scale Factor 1.0 dataset (~6 Million rows, ~220 MB CSV)
# (Uses DuckDB's deterministic TPC-H dbgen standard — no custom random scripts required)
python scripts/generate_tpch_data.py --sf 1.0

# 4. Run the benchmark shootout across all 10 analytical queries
python scripts/run_benchmarks_and_report.py --data data/tpch/lineitem_sf1.csv --threads 8
```

Both engines get the same thread count (`SET threads` in DuckDB), one warm-up run and the median of `--repeat` timed runs per query, with data already in memory. Every PQE time covers the whole query, filter included. `run_scalability_sweep.py --threads 1 2 4 8` produces the strong-scaling dashboard. The scripts find the engine under `build/bin/` or take `--exe`.

**Example result** (TPC-H SF1 lineitem, 6,001,215 rows, AMD Ryzen 7 2700, Windows 11, MinGW GCC 16 Release, DuckDB via Python, 8 threads each, median of 7):

| Query | PQE best (ms) | DuckDB (ms) |
| :--- | ---: | ---: |
| Q2 two-predicate filter | 3.6 | 8.5 |
| Q3 filter + COUNT/SUM/AVG/MIN/MAX | 9.6 | 16.0 |
| Q4 GROUP BY (7 groups) | 5.3 | 28.2 |
| Q5 filter + net sales | 9.1 | 13.5 |
| Q6 filter + COUNT | 2.9 | 4.8 |
| Q7 two-predicate filter + aggregates | 4.1 | 12.3 |
| Q8 filter + GROUP BY | 11.7 | 19.9 |
| Q9 full-table net sales | 2.2 | 7.3 |
| Q10 filter + SUM | 1.5 | 5.0 |

Caveats: these are ten narrow single-table queries with no joins, run on one machine; PQE runs hand-specialised kernels per query, while DuckDB plans general SQL and its timings include the Python client call. PQE stores Price/Discount as 32-bit floats (sums in double), and DuckDB auto-detects DOUBLE columns. On Q2, PQE builds a selection vector while DuckDB only counts. Thread scaling at 8 threads ranges from about 2x (filter-heavy Q3/Q5) to about 6x (GROUP BY Q4).
