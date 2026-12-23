// Correctness test: the parallel (OpenMP) and SIMD operators must return the
// same results as the sequential reference operators.
//
// Builds a synthetic in-memory table with TPC-H-like value ranges, runs every
// operator variant at several thread counts and compares the results.
// Exit code 0 = all checks passed.

#include "pqe/layer1_storage/columnar_table.hpp"
#include "pqe/layer3_execution/sequential/seq_filter.hpp"
#include "pqe/layer3_execution/sequential/seq_aggregator.hpp"
#include "pqe/layer3_execution/sequential/seq_group_by.hpp"
#include "pqe/layer3_execution/parallel/omp_filter.hpp"
#include "pqe/layer3_execution/parallel/omp_aggregator.hpp"
#include "pqe/layer3_execution/parallel/omp_group_by.hpp"

#include <omp.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

    using namespace pqe;
    using namespace pqe::execution;

    int g_failures = 0;
    int g_checks = 0;

    void check(bool ok, const std::string& what) {
        ++g_checks;
        if (!ok) {
            ++g_failures;
            std::cout << "  [FAIL] " << what << "\n";
        }
    }

    // Relative tolerance for floating-point sums computed in a different
    // order. Double-precision reordering error is ~1e-13 here; 1e-9 leaves
    // headroom while still catching single-precision accumulation (~1e-4).
    bool close(double a, double b, double rel = 1e-9) {
        if (a == b) return true;
        const double scale = std::max(std::fabs(a), std::fabs(b));
        return std::fabs(a - b) <= rel * scale;
    }

    std::string fmt(double a, double b) {
        return " (expected " + std::to_string(b) + ", got " + std::to_string(a) + ")";
    }

    storage::ColumnarTable make_table(std::size_t rows) {
        storage::ColumnarTable t;
        t.reserve(rows);
        std::mt19937 rng(42);
        std::uniform_int_distribution<std::int32_t> qty(1, 50);
        std::uniform_real_distribution<float> price(900.0f, 105000.0f);
        std::uniform_int_distribution<int> disc(0, 10);
        std::uniform_int_distribution<std::int32_t> cat(1, 7);
        for (std::size_t i = 0; i < rows; ++i) {
            t.push_back(static_cast<std::int32_t>(i), static_cast<std::int32_t>(i % 1000),
                        qty(rng), price(rng), static_cast<float>(disc(rng)) / 100.0f,
                        cat(rng), "MAIL");
        }
        return t;
    }

    void check_scalar(const sequential::ScalarAggregateResult& got,
                      const sequential::ScalarAggregateResult& ref,
                      const std::string& name) {
        check(got.count == ref.count, name + ": count");
        check(close(got.sum, ref.sum), name + ": sum" + fmt(got.sum, ref.sum));
        check(close(got.avg, ref.avg), name + ": avg" + fmt(got.avg, ref.avg));
        check(got.min == ref.min, name + ": min" + fmt(got.min, ref.min));
        check(got.max == ref.max, name + ": max" + fmt(got.max, ref.max));
    }

    void check_groups(const std::vector<sequential::GroupResultRow>& got,
                      const std::vector<sequential::GroupResultRow>& ref,
                      const std::string& name) {
        check(got.size() == ref.size(), name + ": group count");
        for (std::size_t i = 0; i < std::min(got.size(), ref.size()); ++i) {
            const auto& g = got[i];
            const auto& r = ref[i];
            const std::string k = name + " [cat " + std::to_string(r.category_id) + "]";
            check(g.category_id == r.category_id, k + ": key");
            check(g.metrics.count == r.metrics.count, k + ": count");
            check(g.metrics.sum_quantity == r.metrics.sum_quantity, k + ": sum_quantity");
            check(close(g.metrics.sum_price, r.metrics.sum_price), k + ": sum_price");
            check(g.metrics.min_price == r.metrics.min_price, k + ": min_price");
            check(g.metrics.max_price == r.metrics.max_price, k + ": max_price");
        }
    }

    void run_suite(const storage::ColumnarTable& table, int threads,
                   std::size_t morsel = DEFAULT_MORSEL_SIZE) {
        std::cout << "-- " << table.row_count() << " rows, " << threads << " thread(s), morsel "
                  << morsel << "\n";
        omp_set_num_threads(threads);

        sequential::SeqFilter sf(table);
        sequential::SeqAggregator sa(table);
        sequential::SeqGroupBy sg(table);
        parallel::OmpFilter pf(table, morsel);
        parallel::OmpAggregator pa(table, morsel);
        parallel::OmpGroupBy pg(table, morsel);

        // Filters: identical row IDs in identical (ascending) order.
        const auto s_q25 = sf.filter_quantity_gt(25);
        const auto s_c1 = sf.filter_category_eq(1);
        const auto s_qc = sf.filter_quantity_and_category(20, 5);
        const auto s_none = sf.filter_category_eq(99);
        check(pf.filter_quantity_gt(25) == s_q25, "filter_quantity_gt(25) matches sequential");
        check(pf.filter_category_eq(1) == s_c1, "filter_category_eq(1) matches sequential");
        check(pf.filter_quantity_and_category(20, 5) == s_qc,
              "filter_quantity_and_category(20,5) matches sequential");
        check(pf.filter_category_eq(99).empty() && s_none.empty(), "filter_category_eq(99) is empty");
        auto pred = [&](row_id_t r) { return table.quantities()[r] % 3 == 0; };
        check(pf.filter(pred) == sf.filter(pred), "generic filter matches sequential");
        check(pf.filter_subset(s_q25, pred) == sf.filter_subset(s_q25, pred),
              "filter_subset matches sequential");

        // Scalar aggregates over the full table and over selections.
        check_scalar(pa.aggregate_price(), sa.aggregate_price(), "aggregate_price()");
        check_scalar(pa.aggregate_price_simd(), sa.aggregate_price(), "aggregate_price_simd()");
        check_scalar(pa.aggregate_price(s_q25), sa.aggregate_price(s_q25), "aggregate_price(q>25)");
        check_scalar(pa.aggregate_price_simd(s_q25), sa.aggregate_price(s_q25),
                     "aggregate_price_simd(q>25)");
        check_scalar(pa.aggregate_price(s_qc), sa.aggregate_price(s_qc), "aggregate_price(q>20,c=5)");
        check_scalar(pa.aggregate_price_simd(s_qc), sa.aggregate_price(s_qc),
                     "aggregate_price_simd(q>20,c=5)");
        check_scalar(pa.aggregate_price(s_none), sa.aggregate_price(s_none), "aggregate_price(empty)");
        check_scalar(pa.aggregate_price_simd(s_none), sa.aggregate_price(s_none),
                     "aggregate_price_simd(empty)");

        const double ns_ref = sa.sum_net_sales();
        const double ns_par = pa.sum_net_sales();
        const double ns_simd = pa.sum_net_sales_simd();
        check(close(ns_par, ns_ref), "sum_net_sales()" + fmt(ns_par, ns_ref));
        check(close(ns_simd, ns_ref), "sum_net_sales_simd()" + fmt(ns_simd, ns_ref));
        const double nss_ref = sa.sum_net_sales(s_c1);
        const double nss_par = pa.sum_net_sales(s_c1);
        const double nss_simd = pa.sum_net_sales_simd(s_c1);
        check(close(nss_par, nss_ref), "sum_net_sales(c=1)" + fmt(nss_par, nss_ref));
        check(close(nss_simd, nss_ref), "sum_net_sales_simd(c=1)" + fmt(nss_simd, nss_ref));

        check(close(pa.sum_price(), sa.sum_price()), "sum_price()");
        check(close(pa.sum_price(s_q25), sa.sum_price(s_q25)), "sum_price(q>25)");
        check(pa.sum_quantity() == sa.sum_quantity(), "sum_quantity()");
        check(pa.sum_quantity(s_c1) == sa.sum_quantity(s_c1), "sum_quantity(c=1)");
        check(pa.sum_quantity_where_category(4) == sa.sum_quantity_where_category(4),
              "sum_quantity_where_category(4)");
        check(pa.sum_quantity_where_category_simd(4) == sa.sum_quantity_where_category(4),
              "sum_quantity_where_category_simd(4)");
        check(pa.count(s_q25) == sa.count(s_q25), "count(selection)");

        // GROUP BY.
        check_groups(pg.group_by_category_sorted(), sg.group_by_category_sorted(), "group_by");
        check_groups(pg.group_by_category_sorted(s_q25), sg.group_by_category_sorted(s_q25),
                     "group_by(q>25)");
    }

} // namespace

int main() {
    // Odd row counts exercise morsel and SIMD tail handling.
    const auto big = make_table(1'000'003);
    const auto tiny = make_table(13);
    const storage::ColumnarTable empty;

    for (int threads : {1, 4, 8}) {
        run_suite(big, threads);
    }
    // Non-default morsel sizes, including one smaller than a SIMD vector.
    run_suite(big, 4, 4096);
    run_suite(big, 4, 777'777);
    run_suite(tiny, 4, 3);
    run_suite(tiny, 4);
    run_suite(empty, 4);

    std::cout << (g_checks - g_failures) << "/" << g_checks << " checks passed\n";
    return g_failures == 0 ? 0 : 1;
}
