#include "pqe/common/types.hpp"
#include "pqe/layer1_storage/mmap_reader.hpp"
#include "pqe/layer1_storage/columnar_table.hpp"
#include "pqe/layer1_storage/morsel_allocator.hpp"
#include "pqe/layer3_execution/sequential/seq_scan.hpp"
#include "pqe/layer3_execution/sequential/seq_filter.hpp"
#include "pqe/layer3_execution/sequential/seq_aggregator.hpp"
#include "pqe/layer3_execution/sequential/seq_group_by.hpp"
#include "pqe/layer3_execution/parallel/omp_scan.hpp"
#include "pqe/layer3_execution/parallel/omp_filter.hpp"
#include "pqe/layer3_execution/parallel/omp_aggregator.hpp"
#include "pqe/layer3_execution/parallel/omp_group_by.hpp"
#include "pqe/layer2_planner/benchmark_queries.hpp"
#include "pqe/layer2_planner/planner.hpp"
#include "pqe/layer2_planner/sql_parser.hpp"
#include "pqe/layer3_execution/pipeline/executor.hpp"
#include "pqe/layer5_telemetry/telemetry.hpp"
#include "pqe/layer5_telemetry/speedup_calculator.hpp"
#include <omp.h>

#include <algorithm>
#include <cstdio>
#include <exception>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <iostream>
#include <iomanip>
#include <string_view>
#include <vector>
#include <chrono>

#ifndef PQE_BUILD_TYPE
#define PQE_BUILD_TYPE "unknown"
#endif

namespace {
    // True when the compiler optimised this binary. GCC and Clang define
    // __OPTIMIZE__ at -O1 and above; for MSVC rely on the CMake build type.
    constexpr bool optimised_build() {
#if defined(__OPTIMIZE__)
        return true;
#elif defined(_MSC_VER)
        return std::string_view(PQE_BUILD_TYPE) == "Release" || std::string_view(PQE_BUILD_TYPE) == "RelWithDebInfo"
            || std::string_view(PQE_BUILD_TYPE) == "MinSizeRel";
#else
        return false;
#endif
    }

    void print_banner() {
        std::cout << "===============================================================\n";
        std::cout << "  Parallel Query Execution Engine (PQE) - TPC-H Analytical Core\n";
        std::cout << "  Multi-Core OpenMP & Hardware SIMD Acceleration Benchmark\n";
        std::cout << "===============================================================\n";
    }

    void print_help(std::string_view exec_name) {
        std::cout << "Usage: " << exec_name << " [options]\n\n"
                  << "Options:\n"
                  << "  -h, --help                Show this help message\n"
                  << "  -d, --data <file.csv>     Path to TPC-H lineitem dataset CSV\n"
                  << "  -m, --morsel-size <rows>  Rows per morsel chunk (default: 100000)\n"
                  << "  -i, --inspect <count>     Inspect first N rows of columnar table (default: 5)\n"
                  << "  -t, --threads <num>       Worker thread count (default: 4)\n"
                  << "  -r, --repeat <num>        Timed runs per query; the median is reported (default: 5)\n"
                  << "  -w, --warmup <num>        Untimed warm-up runs per query (default: 1)\n"
                  << "  --engine <name>           fused (hand-written kernels, default), generic\n"
                  << "                            (vectorized query engine) or both (adds a\n"
                  << "                            generic vs fused comparison)\n"
                  << "  --vector-size <rows>      Rows per vector in the generic engine (1-65536, default: 2048)\n"
                  << "  --no-dense-groups         Generic GROUP BY always hashes (no direct array for small keys)\n"
                  << "  --explain                 Print the generic engine's plan for each query\n"
                  << "  --sql <query>             Run a SQL query instead of the benchmark suite\n"
                  << "  --sql-file <file>         Run the ;-separated SQL queries in a file\n"
                  << "  --sql-format <name>       table (default) or tsv (all rows, full precision)\n"
                  << "  --max-rows <num>          Rows shown per query in table format (default: 50)\n"
                  << "  --no-queries              Load the data only, skip the query suite\n";
    }

    // One benchmark query: a name and a callable that runs it and returns the
    // number of matched rows.
    struct Query {
        std::string name;
        std::function<std::size_t()> run;
    };

    // Runs a query `warmup` times untimed, then `repeat` times timed, and
    // returns the run with the median latency.
    pqe::telemetry::QueryMetrics measure(const Query& q, std::size_t total_rows, int warmup, int repeat) {
        for (int i = 0; i < warmup; ++i) {
            (void)q.run();
        }
        std::vector<pqe::telemetry::QueryMetrics> runs;
        runs.reserve(static_cast<std::size_t>(repeat));
        for (int i = 0; i < repeat; ++i) {
            pqe::telemetry::ScopedTimer timer(q.name, total_rows);
            const std::size_t matched = q.run();
            runs.push_back(timer.stop(matched));
        }
        std::sort(runs.begin(), runs.end(), [](const auto& a, const auto& b) {
            return a.duration_microseconds < b.duration_microseconds;
        });
        return runs[runs.size() / 2];
    }

    // Scalar single-threaded reference implementations (no OpenMP, no SIMD).
    std::vector<Query> sequential_queries(const pqe::storage::ColumnarTable& table) {
        using namespace pqe::execution::sequential;
        auto filter = std::make_shared<SeqFilter>(table);
        auto agg = std::make_shared<SeqAggregator>(table);
        auto group_by = std::make_shared<SeqGroupBy>(table);
        const std::size_t n = table.row_count();
        return {
            {"Q1: COUNT(*) (row-count metadata, no scan)", [=] { return agg->count(); }},
            {"Q2: Filter (Quantity > 25 AND CategoryID == 2)", [=] { return filter->filter_quantity_and_category(25, 2).size(); }},
            {"Q3: Filter (Quantity > 25) + Aggregate Price", [=] { return agg->aggregate_price(filter->filter_quantity_gt(25)).count; }},
            {"Q4: GROUP BY CategoryID", [=] { (void)group_by->group_by_category_sorted(); return n; }},
            {"Q5: Filter (CategoryID == 1) + Aggregate Net Sales", [=] { auto s = filter->filter_category_eq(1); (void)agg->sum_net_sales(s); return s.size(); }},
            {"Q6: Filter (Quantity > 45) + COUNT(*)", [=] { return agg->count(filter->filter_quantity_gt(45)); }},
            {"Q7: Filter (Quantity > 20 AND CategoryID == 5) + Aggregate Price", [=] { return agg->aggregate_price(filter->filter_quantity_and_category(20, 5)).count; }},
            {"Q8: Filter (Quantity > 25) + GROUP BY CategoryID", [=] { auto s = filter->filter_quantity_gt(25); (void)group_by->group_by_category_sorted(s); return s.size(); }},
            {"Q9: Full Table Aggregate (Net Sales)", [=] { (void)agg->sum_net_sales(); return n; }},
            {"Q10: Filter (CategoryID == 4) + Aggregate Quantity", [=] { (void)agg->sum_quantity_where_category(4); return n; }},
        };
    }

    // Parallel (OpenMP morsel) implementations. Thread count comes from
    // omp_set_num_threads, so the same code yields T1 and TN.
    std::vector<Query> parallel_queries(const pqe::storage::ColumnarTable& table, std::size_t morsel_size) {
        using namespace pqe::execution::parallel;
        auto filter = std::make_shared<OmpFilter>(table, morsel_size);
        auto agg = std::make_shared<OmpAggregator>(table, morsel_size);
        auto group_by = std::make_shared<OmpGroupBy>(table, morsel_size);
        const std::size_t n = table.row_count();
        return {
            {"Q1: COUNT(*) (row-count metadata, no scan)", [=] { return agg->count(); }},
            {"Q2: Filter (Quantity > 25 AND CategoryID == 2)", [=] { return filter->filter_quantity_and_category(25, 2).size(); }},
            {"Q3: Filter (Quantity > 25) + Aggregate Price", [=] { return agg->aggregate_price(filter->filter_quantity_gt(25)).count; }},
            {"Q4: GROUP BY CategoryID", [=] { (void)group_by->group_by_category_sorted(); return n; }},
            {"Q5: Filter (CategoryID == 1) + Aggregate Net Sales", [=] { auto s = filter->filter_category_eq(1); (void)agg->sum_net_sales(s); return s.size(); }},
            {"Q6: Filter (Quantity > 45) + COUNT(*)", [=] { return agg->count(filter->filter_quantity_gt(45)); }},
            {"Q7: Filter (Quantity > 20 AND CategoryID == 5) + Aggregate Price", [=] { return agg->aggregate_price(filter->filter_quantity_and_category(20, 5)).count; }},
            {"Q8: Filter (Quantity > 25) + GROUP BY CategoryID", [=] { auto s = filter->filter_quantity_gt(25); (void)group_by->group_by_category_sorted(s); return s.size(); }},
            {"Q9: Full Table Aggregate (Net Sales)", [=] { (void)agg->sum_net_sales(); return n; }},
            {"Q10: Filter (CategoryID == 4) + Aggregate Quantity", [=] { (void)agg->sum_quantity_where_category(4); return n; }},
        };
    }

    // SIMD variants (parallel + AVX2/NEON aggregation), keyed by query index.
    // Each runs the whole query, filter included.
    std::vector<std::pair<std::size_t, Query>> simd_queries(const pqe::storage::ColumnarTable& table, std::size_t morsel_size) {
        using namespace pqe::execution::parallel;
        auto filter = std::make_shared<OmpFilter>(table, morsel_size);
        auto agg = std::make_shared<OmpAggregator>(table, morsel_size);
        const std::size_t n = table.row_count();
        return {
            {2, {"Q3: SIMD Filter + Aggregate Price", [=] { return agg->aggregate_price_simd(filter->filter_quantity_gt(25)).count; }}},
            {4, {"Q5: SIMD Filter + Aggregate Net Sales", [=] { auto s = filter->filter_category_eq(1); (void)agg->sum_net_sales_simd(s); return s.size(); }}},
            {6, {"Q7: SIMD Multi-Predicate + Aggregate Price", [=] { return agg->aggregate_price_simd(filter->filter_quantity_and_category(20, 5)).count; }}},
            {8, {"Q9: SIMD Full Table Aggregate (Net Sales)", [=] { (void)agg->sum_net_sales_simd(); return n; }}},
            {9, {"Q10: SIMD Filter + Aggregate Quantity", [=] { (void)agg->sum_quantity_where_category_simd(4); return n; }}},
        };
    }

    enum class Engine { FUSED, GENERIC, BOTH };

    struct RunConfig {
        int threads;
        std::size_t morsel_size;
        int warmup;
        int repeat;
        Engine engine{Engine::FUSED};
        std::size_t vector_size{pqe::execution::pipeline::DEFAULT_VECTOR_SIZE};
        bool explain{false};
        bool dense_groups{true};
    };

    // Generic engine: the same ten queries as builder plans, run by the
    // vectorized pipeline executor. T1 and TN run the same plans, so the
    // speedup measures thread scaling; `fused_tn_ms` (if given) is the
    // hand-written kernels' TN time for the generic/fused ratio.
    void run_generic(const pqe::storage::ColumnarTable& table, const RunConfig& cfg,
                     const std::vector<double>& fused_tn_ms) {
        using namespace pqe::execution::pipeline;
        const std::size_t total_rows = table.row_count();
        const ExecOptions opts{cfg.vector_size, cfg.morsel_size, cfg.dense_groups};

        std::cout << "\n===============================================================\n";
        std::cout << "  GENERIC ENGINE (vectorized interpreter, vector size " << cfg.vector_size << ")\n";
        std::cout << "  T1 and TN run the same generic plans; no hand-written kernels\n";
        std::cout << "===============================================================\n";

        std::vector<Query> queries;
        for (const auto& nq : pqe::query::benchmark_queries()) {
            auto plan = std::make_shared<pqe::query::PhysicalPlan>(
                pqe::query::plan_query(nq.plan, pqe::storage::ColumnarTable::schema()));
            if (cfg.explain) {
                std::cout << "[PLAN] " << nq.id << ": " << plan->explain(pqe::storage::ColumnarTable::schema()) << "\n";
            }
            queries.push_back({nq.id + ": " + nq.label, [&table, plan, opts] { return execute(*plan, table, opts).row_count(); }});
        }

        omp_set_num_threads(1);
        std::vector<pqe::telemetry::QueryMetrics> t1;
        for (const auto& q : queries) t1.push_back(measure(q, total_rows, cfg.warmup, cfg.repeat));
        omp_set_num_threads(cfg.threads);

        for (std::size_t i = 0; i < queries.size(); ++i) {
            const auto tn = measure(queries[i], total_rows, cfg.warmup, cfg.repeat);
            const double t1_ms = t1[i].duration_milliseconds;
            const double tn_ms = tn.duration_milliseconds;
            std::cout << "[GENERIC] " << queries[i].name.substr(0, queries[i].name.find(':')) << std::fixed
                      << std::setprecision(2) << ": T1 = " << t1_ms << " ms | TN = " << tn_ms << " ms | speedup = "
                      << (tn_ms > 0 ? t1_ms / tn_ms : 0.0) << "x";
            // Ratios of sub-10-microsecond timings (metadata queries) are noise.
            if (i < fused_tn_ms.size() && fused_tn_ms[i] >= 0.01 && tn_ms >= 0.01) {
                std::cout << " | fused TN = " << fused_tn_ms[i] << " ms | generic/fused = " << tn_ms / fused_tn_ms[i] << "x";
            }
            std::cout << "\n";
        }
    }

    struct SqlConfig {
        std::vector<std::string> queries;
        bool tsv{false};
        std::size_t max_rows{50};
    };

    std::string format_value(const pqe::query::Value& v, int digits) {
        if (v.null || !pqe::is_floating(v.type)) return v.to_string();
        char buf[40];
        std::snprintf(buf, sizeof buf, "%.*g", digits, v.f);
        return buf;
    }

    // Full precision, and floats always look like floats: 3 is printed as 3.0.
    std::string format_tsv(const pqe::query::Value& v) {
        std::string s = format_value(v, 17);
        const bool whole = s.find_first_not_of("-0123456789") == std::string::npos;
        if (!v.null && pqe::is_floating(v.type) && whole) s += ".0";
        return s;
    }

    void print_table(const pqe::execution::pipeline::QueryResult& r, std::size_t max_rows) {
        const std::size_t shown = std::min(max_rows, r.rows.size());
        std::vector<std::vector<std::string>> cells(shown + 1);
        std::vector<std::size_t> width;
        for (const auto& c : r.columns) {
            cells[0].push_back(c.name);
            width.push_back(c.name.size());
        }
        for (std::size_t i = 0; i < shown; ++i) {
            for (std::size_t c = 0; c < r.columns.size(); ++c) {
                cells[i + 1].push_back(format_value(r.rows[i][c], 10));
                width[c] = std::max(width[c], cells[i + 1][c].size());
            }
        }
        for (std::size_t i = 0; i < cells.size(); ++i) {
            for (std::size_t c = 0; c < width.size(); ++c) {
                std::cout << (c ? " | " : "") << std::right << std::setw(static_cast<int>(width[c])) << cells[i][c];
            }
            std::cout << "\n";
            if (i > 0) continue;
            for (std::size_t c = 0; c < width.size(); ++c) std::cout << (c ? "-+-" : "") << std::string(width[c], '-');
            std::cout << "\n";
        }
        if (shown < r.rows.size()) std::cout << "... " << r.rows.size() - shown << " more rows (--max-rows)\n";
    }

    // Runs each query with the generic engine. A failed query prints its error
    // and the rest still run; returns false if any failed. The "[SQL] n ok" and
    // "[SQL] n error" lines are parsed by scripts/fuzz_duckdb.py.
    bool run_sql(const pqe::storage::ColumnarTable& table, const RunConfig& cfg, const SqlConfig& sql) {
        using namespace pqe::execution::pipeline;
        const auto& schema = pqe::storage::ColumnarTable::schema();
        omp_set_num_threads(cfg.threads);
        bool all_ok = true;
        for (std::size_t i = 0; i < sql.queries.size(); ++i) {
            const std::string& text = sql.queries[i];
            const std::string tag = "[SQL] " + std::to_string(i + 1);
            if (!sql.tsv) std::cout << "\n" << tag << ": " << text << "\n";
            try {
                const auto start = std::chrono::steady_clock::now();
                const auto plan = pqe::query::plan_query(pqe::query::parse_sql(text, schema), schema);
                const auto result = execute(plan, table, {cfg.vector_size, cfg.morsel_size, cfg.dense_groups});
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                if (cfg.explain) std::cout << "[PLAN] " << plan.explain(schema) << "\n";
                if (sql.tsv) {
                    std::cout << tag << " ok " << result.rows.size() << "\n";
                    for (const auto& row : result.rows) {
                        for (std::size_t c = 0; c < row.size(); ++c) std::cout << (c ? "\t" : "") << format_tsv(row[c]);
                        std::cout << "\n";
                    }
                } else {
                    print_table(result, sql.max_rows);
                    std::cout << "(" << result.rows.size() << (result.rows.size() == 1 ? " row, " : " rows, ")
                              << std::fixed << std::setprecision(2) << ms << " ms)\n";
                }
            } catch (const pqe::query::ParseError& e) {
                all_ok = false;
                std::cout << tag << " error at character " << e.position() + 1 << ": " << e.what() << "\n";
            } catch (const std::exception& e) {
                all_ok = false;
                std::cout << tag << " error: " << e.what() << "\n";
            }
        }
        return all_ok;
    }

    void run_benchmark(const pqe::storage::ColumnarTable& table, const RunConfig& cfg) {
        if (cfg.engine == Engine::GENERIC) {
            run_generic(table, cfg, {});
            return;
        }
        const std::size_t total_rows = table.row_count();
        std::vector<double> fused_tn_ms;

        std::cout << "\n===============================================================\n";
        std::cout << "  SCALAR SEQUENTIAL REFERENCE (no OpenMP, no SIMD)\n";
        std::cout << "  median of " << cfg.repeat << " runs after " << cfg.warmup << " warm-up run(s)\n";
        std::cout << "===============================================================\n";
        const auto seq = sequential_queries(table);
        std::vector<pqe::telemetry::QueryMetrics> scalar;
        for (const auto& q : seq) {
            scalar.push_back(measure(q, total_rows, cfg.warmup, cfg.repeat));
            scalar.back().print_report();
        }

        // T1 and TN both run the parallel operators, so S_N = T1/TN measures
        // thread scaling only. The scalar reference above differs in
        // algorithm (hash map vs. direct array GROUP BY, scalar vs. AVX2
        // filters) and is reported separately.
        const auto par = parallel_queries(table, cfg.morsel_size);
        omp_set_num_threads(1);
        std::vector<pqe::telemetry::QueryMetrics> t1;
        for (const auto& q : par) {
            t1.push_back(measure(q, total_rows, cfg.warmup, cfg.repeat));
        }

        std::cout << "\n===============================================================\n";
        std::cout << "  EXECUTING PARALLEL QUERIES (TN = " << cfg.threads << ")\n";
        std::cout << "  T1 = same parallel operators on 1 thread\n";
        std::cout << "===============================================================\n";
        omp_set_num_threads(cfg.threads);
        const auto simd = simd_queries(table, cfg.morsel_size);
        const auto simd_arch = pqe::execution::parallel::OmpAggregator::get_simd_architecture_name();

        for (std::size_t i = 0; i < par.size(); ++i) {
            const auto tn = measure(par[i], total_rows, cfg.warmup, cfg.repeat);
            fused_tn_ms.push_back(tn.duration_milliseconds);
            pqe::telemetry::ParallelSpeedupMetrics speedup{t1[i], tn, cfg.threads};
            speedup.print_report();
            std::cout << "  -> Scalar Seq Ref:  " << std::fixed << std::setprecision(2)
                      << scalar[i].duration_milliseconds << " ms\n";

            for (const auto& [idx, sq] : simd) {
                if (idx != i) continue;
                const auto m = measure(sq, total_rows, cfg.warmup, cfg.repeat);
                std::cout << "[TELEMETRY - SIMD SPEEDUP (" << simd_arch << ")] " << sq.name.substr(0, sq.name.find(':'))
                          << ": -> Par Time (TN): " << std::fixed << std::setprecision(2) << m.duration_milliseconds << " ms\n";
            }
        }

        if (cfg.engine == Engine::BOTH) run_generic(table, cfg, fused_tn_ms);
    }
}

int main(int argc, char* argv[]) {
    print_banner();

    std::string data_path = "data/tpch/lineitem_sf1.csv";
    std::size_t morsel_size = pqe::DEFAULT_MORSEL_SIZE;
    std::size_t inspect_count = 5;
    bool run_queries = true;
    int num_threads = 4;
    int repeat = 5;
    int warmup = 1;
    Engine engine = Engine::FUSED;
    std::size_t vector_size = pqe::execution::pipeline::DEFAULT_VECTOR_SIZE;
    bool explain = false;
    bool dense_groups = true;
    SqlConfig sql;

    const std::vector<std::string_view> args(argv + 1, argv + argc);
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "-h" || args[i] == "--help") {
            print_help(argv[0]);
            return 0;
        } else if ((args[i] == "-d" || args[i] == "--data") && i + 1 < args.size()) {
            data_path = std::string(args[++i]);
        } else if ((args[i] == "-m" || args[i] == "--morsel-size") && i + 1 < args.size()) {
            morsel_size = static_cast<std::size_t>(std::stoull(std::string(args[++i])));
        } else if ((args[i] == "-i" || args[i] == "--inspect") && i + 1 < args.size()) {
            inspect_count = static_cast<std::size_t>(std::stoull(std::string(args[++i])));
        } else if ((args[i] == "-t" || args[i] == "--threads") && i + 1 < args.size()) {
            num_threads = std::stoi(std::string(args[++i]));
        } else if ((args[i] == "-r" || args[i] == "--repeat") && i + 1 < args.size()) {
            repeat = std::max(1, std::stoi(std::string(args[++i])));
        } else if ((args[i] == "-w" || args[i] == "--warmup") && i + 1 < args.size()) {
            warmup = std::max(0, std::stoi(std::string(args[++i])));
        } else if (args[i] == "--engine" && i + 1 < args.size()) {
            const auto name = args[++i];
            if (name == "fused") engine = Engine::FUSED;
            else if (name == "generic") engine = Engine::GENERIC;
            else if (name == "both") engine = Engine::BOTH;
            else {
                std::cerr << "[ERROR] --engine must be fused, generic or both\n";
                return 1;
            }
        } else if (args[i] == "--vector-size" && i + 1 < args.size()) {
            vector_size = static_cast<std::size_t>(std::stoull(std::string(args[++i])));
            if (vector_size == 0 || vector_size > pqe::execution::pipeline::MAX_VECTOR_SIZE) {
                std::cerr << "[ERROR] --vector-size must be between 1 and "
                          << pqe::execution::pipeline::MAX_VECTOR_SIZE << "\n";
                return 1;
            }
        } else if (args[i] == "--sql" && i + 1 < args.size()) {
            auto statements = pqe::query::split_statements(args[++i]);
            sql.queries.insert(sql.queries.end(), statements.begin(), statements.end());
        } else if (args[i] == "--sql-file" && i + 1 < args.size()) {
            const std::string path(args[++i]);
            std::ifstream file(path, std::ios::binary);
            if (!file) {
                std::cerr << "[ERROR] Could not open SQL file '" << path << "'\n";
                return 1;
            }
            std::ostringstream text;
            text << file.rdbuf();
            auto statements = pqe::query::split_statements(text.str());
            sql.queries.insert(sql.queries.end(), statements.begin(), statements.end());
        } else if (args[i] == "--sql-format" && i + 1 < args.size()) {
            const auto name = args[++i];
            if (name != "table" && name != "tsv") {
                std::cerr << "[ERROR] --sql-format must be table or tsv\n";
                return 1;
            }
            sql.tsv = name == "tsv";
        } else if (args[i] == "--max-rows" && i + 1 < args.size()) {
            sql.max_rows = static_cast<std::size_t>(std::stoull(std::string(args[++i])));
        } else if (args[i] == "--no-dense-groups") {
            dense_groups = false;
        } else if (args[i] == "--explain") {
            explain = true;
        } else if (args[i] == "--no-queries") {
            run_queries = false;
        }
    }

    std::cout << "[CONFIG] Build Type: " << (std::string_view(PQE_BUILD_TYPE).empty() ? "(none)" : PQE_BUILD_TYPE)
              << (optimised_build() ? " (optimised)" : " (NOT optimised)") << "\n";
    if (!optimised_build()) {
        std::cout << "[WARNING] Unoptimised build: timings are not representative. "
                     "Rebuild with -DCMAKE_BUILD_TYPE=Release.\n";
    }
    std::cout << "[CONFIG] Target Dataset: " << data_path << "\n";
    std::cout << "[CONFIG] Morsel Chunk Size: " << morsel_size << " rows\n";
    if (morsel_size == 0) {
        std::cerr << "[ERROR] --morsel-size must be at least 1\n";
        return 1;
    }
    std::cout << "[CONFIG] Engine: " << (engine == Engine::FUSED ? "fused" : engine == Engine::GENERIC ? "generic" : "both")
              << (engine == Engine::FUSED ? "" : ", vector size " + std::to_string(vector_size) + " rows"
                  + (dense_groups ? "" : ", GROUP BY always hashes")) << "\n";
    std::cout << "[CONFIG] Threads: " << num_threads << ", timed runs: " << repeat << " (median), warm-up runs: " << warmup << "\n";
    std::cout << "---------------------------------------------------------------\n";

    // Step 1: Memory-Mapped File Ingestion
    std::cout << "[STAGE 1] Initiating memory-mapped ingestion (mmap)...\n";
    auto t_map_start = std::chrono::high_resolution_clock::now();
    
    pqe::storage::MmapReader reader;
    if (!reader.open(data_path)) {
        std::cerr << "[ERROR] Could not open dataset file at '" << data_path << "'.\n"
                  << "Please generate it using: python scripts/generate_tpch_data.py --sf 1.0\n";
        return 1;
    }
    
    auto t_map_end = std::chrono::high_resolution_clock::now();
    double map_duration_ms = std::chrono::duration<double, std::milli>(t_map_end - t_map_start).count();
    double file_size_mb = static_cast<double>(reader.size()) / (1024.0 * 1024.0);

    std::cout << "  -> File mapped successfully: " << std::fixed << std::setprecision(2)
              << file_size_mb << " MB in " << map_duration_ms << " ms\n";

    // Step 2: Ingest into Columnar Memory Buffer
    std::cout << "[STAGE 2] Parsing raw bytes into contiguous columnar vectors...\n";
    auto t_parse_start = std::chrono::high_resolution_clock::now();

    pqe::storage::ColumnarTable table;
    if (!table.load_from_mmap(reader)) {
        std::cerr << "[ERROR] Failed to parse CSV content into ColumnarTable.\n";
        return 1;
    }

    auto t_parse_end = std::chrono::high_resolution_clock::now();
    double parse_duration_ms = std::chrono::duration<double, std::milli>(t_parse_end - t_parse_start).count();
    double throughput_rows_sec = (static_cast<double>(table.row_count()) / (parse_duration_ms / 1000.0));
    double memory_mb = static_cast<double>(table.memory_usage_bytes()) / (1024.0 * 1024.0);

    std::cout << "  -> Ingestion complete: " << table.row_count() << " rows ingested\n";
    std::cout << "  -> Columnar Memory Allocated: " << std::fixed << std::setprecision(2) << memory_mb << " MB\n";
    std::cout << "  -> Ingestion Latency: " << parse_duration_ms << " ms ("
              << std::fixed << std::setprecision(0) << throughput_rows_sec << " rows/sec)\n";

    if (!sql.queries.empty()) {
        std::cout << "---------------------------------------------------------------\n";
        const RunConfig cfg{num_threads, morsel_size, warmup, repeat, Engine::GENERIC, vector_size, explain, dense_groups};
        return run_sql(table, cfg, sql) ? 0 : 1;
    }

    // Step 3: Inspect sample rows
    if (inspect_count > 0 && !table.empty()) {
        std::cout << "---------------------------------------------------------------\n";
        std::cout << "[SAMPLE] First " << std::min(inspect_count, table.row_count()) << " records (TPC-H lineitem mapping):\n";
        std::cout << std::left 
                  << std::setw(14) << "OrderKey(Tx)"
                  << std::setw(14) << "PartKey(Cust)"
                  << std::setw(8)  << "Qty"
                  << std::setw(14) << "ExtPrice"
                  << std::setw(10) << "Discount"
                  << std::setw(12) << "Line#(Cat)"
                  << std::setw(12) << "ShipMode" << "\n";
        std::cout << std::string(84, '-') << "\n";

        for (std::size_t i = 0; i < std::min(inspect_count, table.row_count()); ++i) {
            auto row = table.get_row(i);
            std::cout << std::left 
                      << std::setw(14) << row.transaction_id
                      << std::setw(14) << row.customer_id
                      << std::setw(8)  << row.quantity
                      << std::setw(14) << std::fixed << std::setprecision(2) << row.price
                      << std::setw(10) << std::fixed << std::setprecision(2) << row.discount
                      << std::setw(12) << row.category_id
                      << std::setw(12) << row.store_region << "\n";
        }
    }

    // Step 4: Morsel Partitioning Diagnostics
    std::cout << "---------------------------------------------------------------\n";
    std::cout << "[STAGE 3] Partitioning dataset into " << morsel_size << "-row morsels...\n";
    pqe::storage::MorselAllocator allocator(table, morsel_size);

    std::cout << "  -> Total morsels created: " << allocator.morsel_count() << "\n";
    for (const auto& morsel : allocator.all_morsels()) {
        if (morsel.morsel_id < 3 || morsel.morsel_id >= allocator.morsel_count() - 2) {
            std::cout << "     Morsel #" << morsel.morsel_id 
                      << " : Rows [" << morsel.start_row << ", " << morsel.end_row << ")"
                      << " (" << morsel.row_count() << " rows)\n";
        } else if (morsel.morsel_id == 3) {
            std::cout << "     ... [Morsels #3 to #" << allocator.morsel_count() - 3 << " omitted for display] ...\n";
        }
    }

    // Step 5: Always run or conditionally run sequential & parallel query suite
    if (run_queries) {
        run_benchmark(table, RunConfig{num_threads, morsel_size, warmup, repeat, engine, vector_size, explain, dense_groups});
    }

    std::cout << "===============================================================\n";
    std::cout << "[STATUS] TPC-H Benchmark Suite executed successfully!\n";
    std::cout << "===============================================================\n";

    // Step 6: Memory safety & cleanup
    std::cout << "[CLEANUP] Releasing columnar memory (" << std::fixed << std::setprecision(2) << memory_mb << " MB)...\n";
    table.clear();
    std::cout << "[CLEANUP] All allocated memory freed successfully.\n";

    return 0;
}
