// Tests for the query layer (layer 2) and the vectorized pipeline executor.
// Exit code 0 = all checks passed.

#include "pqe/common/logical_type.hpp"
#include "pqe/layer1_storage/columnar_table.hpp"
#include "pqe/layer2_planner/binder.hpp"
#include "pqe/layer2_planner/expression.hpp"
#include "pqe/layer3_execution/pipeline/data_chunk.hpp"
#include "pqe/layer3_execution/pipeline/expression_executor.hpp"
#include "pqe/layer2_planner/benchmark_queries.hpp"
#include "pqe/layer2_planner/logical_plan.hpp"
#include "pqe/layer2_planner/planner.hpp"
#include "pqe/layer3_execution/pipeline/executor.hpp"
#include "pqe/layer3_execution/sequential/seq_aggregator.hpp"
#include "pqe/layer3_execution/sequential/seq_filter.hpp"
#include "pqe/layer3_execution/sequential/seq_group_by.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <functional>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

    using namespace pqe;
    using namespace pqe::execution::pipeline;
    using namespace pqe::query;
    using namespace pqe::execution;

    int g_failures = 0;
    int g_checks = 0;
    int g_skipped = 0;

    void check(bool ok, const std::string& what) {
        ++g_checks;
        if (!ok) {
            ++g_failures;
            std::cout << "  [FAIL] " << what << "\n";
        }
    }

    storage::ColumnarTable make_table(std::size_t rows, std::uint32_t seed = 42) {
        storage::ColumnarTable t;
        t.reserve(rows);
        std::mt19937 rng(seed);
        std::uniform_int_distribution<std::int32_t> qty(1, 50);
        std::uniform_real_distribution<float> price(900.0f, 105000.0f);
        std::uniform_int_distribution<int> disc(0, 10);
        std::uniform_int_distribution<std::int32_t> cat(1, 7);
        std::uniform_int_distribution<std::int32_t> cust(1, 150000);
        for (std::size_t i = 0; i < rows; ++i) {
            t.push_back(static_cast<std::int32_t>(i + 1), cust(rng), qty(rng), price(rng),
                        static_cast<float>(disc(rng)) / 100.0f, cat(rng), "R");
        }
        return t;
    }

    // ---------------------------------------------------------------- M1a
    void test_schema_and_chunks() {
        std::cout << "[schema and chunks]\n";
        const auto t = make_table(5000);
        const auto& s = storage::ColumnarTable::schema();

        check(s.size() == 6, "schema has 6 numeric columns");
        check(s[2].name == "Quantity" && s[2].type == LogicalType::INT32, "Quantity is INT32");
        check(s[3].name == "Price" && s[3].type == LogicalType::FLOAT32, "Price is FLOAT32");
        check(storage::ColumnarTable::column_index("categoryid") == 5u, "lookup is case-insensitive");
        check(!storage::ColumnarTable::column_index("StoreRegion").has_value(), "strings not in schema");
        check(!storage::ColumnarTable::column_index("nope").has_value(), "unknown column");

        const auto q = t.column(2).as<std::int32_t>();
        check(q.data() == t.quantities().data() && q.size() == t.row_count(), "column view is zero-copy");
        const auto p = t.column(3).as<float>();
        check(p.data() == t.prices().data(), "Price view points at price column");
        check(t.column(99).data == nullptr, "out-of-range column is empty");

        std::vector<bool> needed(s.size(), false);
        needed[2] = needed[3] = true;
        DataChunk chunk;
        load_chunk(t, needed, 4096, 904, chunk);
        check(chunk.count == 904 && chunk.base_row == 4096, "chunk bounds");
        check(chunk.active_count() == 904 && chunk.sel == nullptr, "chunk starts fully selected");
        check(chunk.columns[2].as<std::int32_t>()[0] == t.quantities()[4096], "chunk column offset");
        check(chunk.columns[3].as<float>()[903] == t.prices()[4999], "chunk last row");
        check(!chunk.columns[0].valid() && !chunk.columns[5].valid(), "unneeded columns not loaded");

        check(type_size(LogicalType::FLOAT64) == 8 && type_size(LogicalType::BOOL) == 1, "type sizes");
        check(dispatch_type(LogicalType::FLOAT32, [](auto tag) {
                  using T = typename decltype(tag)::type;
                  return sizeof(T);
              }) == 4, "dispatch_type");
    }


    // ---------------------------------------------------------------- M1b
    bool throws_bind_error(const std::function<void()>& f) {
        try { f(); } catch (const BindError&) { return true; }
        return false;
    }

    void test_binder() {
        std::cout << "[binder]\n";
        const auto& schema = storage::ColumnarTable::schema();
        auto bind1 = [&](const E& e) { Binder b(schema); return b.bind(e); };

        check(throws_bind_error([&] { (void)bind1(col("Nope") > 1); }), "unknown column rejected");
        check(throws_bind_error([&] { (void)bind1((col("Quantity") > 1) + 1); }), "arithmetic on BOOL rejected");
        check(throws_bind_error([&] { (void)bind1(col("Quantity") && col("Price")); }), "AND on numbers rejected");
        check(throws_bind_error([&] { (void)bind1(col("Price") / 0); }), "division by literal zero rejected");
        check(throws_bind_error([&] { (void)bind1((col("Quantity") > 1) < 3); }), "BOOL vs number rejected");

        auto q = bind1(col("quantity") > 25);
        check(q->type == LogicalType::BOOL, "comparison is BOOL");
        check(q->children[0]->kind == ExprKind::COLUMN && q->children[0]->type == LogicalType::INT32 &&
              q->children[1]->type == LogicalType::INT32, "Quantity > 25 compares as INT32, no cast");
        check(q->children[0]->column_name == "Quantity", "column name normalised to schema");

        auto p1 = bind1(col("Price") > 1000.5);
        check(p1->children[0]->kind == ExprKind::COLUMN && p1->children[1]->type == LogicalType::FLOAT32,
              "Price > 1000.5 compares as FLOAT32 (literal is exact)");
        auto p2 = bind1(col("Price") > 0.1);
        check(p2->children[0]->kind == ExprKind::CAST && p2->children[0]->type == LogicalType::FLOAT64,
              "Price > 0.1 compares as FLOAT64 (literal is not exact in float)");
        auto p3 = bind1(col("Quantity") > 25.5);
        check(p3->children[0]->type == LogicalType::FLOAT64, "Quantity > 25.5 compares as FLOAT64");

        check(bind1(col("Quantity") * 2)->type == LogicalType::INT64, "INT * INT -> INT64");
        check(bind1(col("Quantity") / 2)->type == LogicalType::FLOAT64, "division -> FLOAT64");
        check(bind1(col("Price") * col("Quantity"))->type == LogicalType::FLOAT64, "FLOAT * INT -> FLOAT64");

        auto folded = bind1(E(2) + 3);
        check(folded->kind == ExprKind::LITERAL && folded->literal == Value::int64(5), "constant folding 2 + 3");
        auto folded2 = bind1(col("Quantity") > E(10) * 2);
        check(folded2->children[1]->kind == ExprKind::LITERAL, "constant subtree folded inside comparison");

        Binder shared(schema);
        auto a = shared.bind(col("Quantity") > 1 && col("Price") < 2.0);
        auto b = shared.bind(col("Price") * (1.0 - col("Discount")));
        check(shared.columns_used()[2] && shared.columns_used()[3] && shared.columns_used()[4] &&
              !shared.columns_used()[0] && !shared.columns_used()[5], "columns_used tracks referenced columns");
        check(a->slot != b->slot && shared.num_slots() >= 4, "slots are unique across bound expressions");

        auto t = make_table(10);
        auto net = bind1(col("Price") * (1.0 - col("Discount")) * col("Quantity"));
        const double expect = static_cast<double>(t.prices()[3]) * (1.0 - static_cast<double>(t.discounts()[3])) *
                              static_cast<double>(t.quantities()[3]);
        check(evaluate_row(*net, &t, 3) == Value::float64(expect), "scalar evaluator: net sales in double");
    }

    // Random expression generator over the six numeric columns.
    struct ExprGen {
        std::mt19937 rng;
        explicit ExprGen(std::uint32_t seed) : rng(seed) {}

        int pick(int n) { return std::uniform_int_distribution<int>(0, n - 1)(rng); }

        E literal() {
            switch (pick(12)) {
                case 0: return 0;
                case 1: return 1;
                case 2: return 3;
                case 3: return 7;
                case 4: return 25;
                case 5: return 45;
                case 6: return 0.05;
                case 7: return 0.1;
                case 8: return 1000.5;
                case 9: return 50000.0f;
                case 10: return static_cast<std::int64_t>(3'000'000'000LL);
                default: return -1;
            }
        }

        E numeric(int depth) {
            static const char* cols[] = {"TransactionID", "CustomerID", "Quantity", "Price", "Discount", "CategoryID"};
            const int choice = depth <= 0 ? pick(2) : pick(5);
            switch (choice) {
                case 0: return col(cols[pick(6)]);
                case 1: return literal();
                case 2: case 3: {
                    const ArithOp ops[] = {ArithOp::ADD, ArithOp::SUB, ArithOp::MUL, ArithOp::DIV};
                    return arith(ops[pick(4)], numeric(depth - 1), numeric(depth - 1));
                }
                default: {
                    const LogicalType ts[] = {LogicalType::INT32, LogicalType::INT64, LogicalType::FLOAT32, LogicalType::FLOAT64};
                    return cast(numeric(depth - 1), ts[pick(4)]);
                }
            }
        }

        E boolean(int depth) {
            const int choice = depth <= 0 ? 0 : pick(7);
            switch (choice) {
                case 0: case 1: case 2: {
                    const CompareOp ops[] = {CompareOp::EQ, CompareOp::NE, CompareOp::LT, CompareOp::LE, CompareOp::GT, CompareOp::GE};
                    return compare(ops[pick(6)], numeric(depth - 1), numeric(depth - 1));
                }
                case 3: return boolean(depth - 1) && boolean(depth - 1);
                case 4: return boolean(depth - 1) || boolean(depth - 1);
                case 5: return !boolean(depth - 1);
                default: return pick(4) == 0 ? E(pick(2) == 0) : cast(numeric(depth - 1), LogicalType::BOOL);
            }
        }
    };

    Value read_value(const EvalVec& v, std::size_t i) {
        if (v.is_const) return v.constant;
        return dispatch_type(v.type, [&](auto tag) {
            using T = typename decltype(tag)::type;
            return value_from<T>(v.as<T>()[i]);
        });
    }

    // Vectorized result must equal the scalar reference at every active row.
    // Expressions that do not bind (e.g. division by literal zero) count as passing.
    bool vectorized_matches_scalar(const E& unbound, const storage::ColumnarTable& t, std::size_t vs,
                                   bool sparse, std::mt19937& rng, std::string& why) {
        Binder b(storage::ColumnarTable::schema());
        ExprPtr e;
        try { e = b.bind(unbound); } catch (const BindError&) { return true; }

        ExprScratch scratch;
        scratch.prepare(b.num_slots(), vs);
        std::vector<sel_t> init(vs);
        DataChunk chunk;
        for (std::size_t start = 0; start < t.row_count(); start += vs) {
            const std::size_t cnt = std::min(vs, t.row_count() - start);
            load_chunk(t, b.columns_used(), static_cast<row_id_t>(start), cnt, chunk);
            SelView in{nullptr, cnt};
            if (sparse) {
                std::size_t n = 0;
                for (std::size_t i = 0; i < cnt; ++i) if (rng() % 3 != 0) init[n++] = static_cast<sel_t>(i);
                in = SelView{init.data(), n};
            }
            if (e->type == LogicalType::BOOL) {
                const SelView got = select_rows(*e, chunk, in, scratch);
                std::vector<std::size_t> expect;
                for (std::size_t k = 0; k < in.n; ++k) {
                    if (evaluate_row(*e, &t, static_cast<row_id_t>(start + in[k])).i != 0) expect.push_back(in[k]);
                }
                bool same = got.n == expect.size();
                for (std::size_t k = 0; same && k < got.n; ++k) same = got[k] == expect[k];
                if (!same) { why = "selection differs"; return false; }
                const EvalVec bv = evaluate(*e, chunk, in, scratch);
                std::size_t ones = 0;
                for (std::size_t k = 0; k < in.n; ++k) ones += read_value(bv, in[k]).i != 0 ? 1u : 0u;
                if (ones != expect.size()) { why = "boolean values differ from selection"; return false; }
            } else {
                const EvalVec v = evaluate(*e, chunk, in, scratch);
                if (v.type != e->type) { why = "result type differs"; return false; }
                for (std::size_t k = 0; k < in.n; ++k) {
                    const Value got = read_value(v, in[k]);
                    const Value want = evaluate_row(*e, &t, static_cast<row_id_t>(start + in[k]));
                    if (!(got == want)) {
                        why = "row " + std::to_string(start + in[k]) + ": got " + got.to_string() + ", want " + want.to_string();
                        return false;
                    }
                }
            }
        }
        return true;
    }

    void test_vectorized_expressions() {
        std::cout << "[vectorized expressions vs scalar reference]\n";
        const auto t = make_table(3001, 7);
        ExprGen gen(2024);
        std::mt19937 rng(99);
        const std::size_t sizes[] = {1, 7, 1000, 2048, 65536};
        int failures = 0;
        for (int iter = 0; iter < 1500; ++iter) {
            const bool want_bool = iter % 2 == 0;
            const E e = want_bool ? gen.boolean(1 + iter % 4) : gen.numeric(1 + iter % 4);
            const std::size_t vs = sizes[iter % 5];
            const bool sparse = (iter / 2) % 2 == 1;
            std::string why;
            const bool ok = vectorized_matches_scalar(e, t, vs, sparse, rng, why);
            if (!ok && failures++ < 5) {
                std::cout << "    " << e.to_string() << " [vs=" << vs << (sparse ? ", sparse" : "") << "]: " << why << "\n";
            }
            check(ok, "random expression " + std::to_string(iter));
        }

        // Hand-picked filters, including the shapes used by Q2-Q10.
        const E fixed[] = {
            col("Quantity") > 25 && col("CategoryID") == 2,
            col("Quantity") > 45,
            col("CategoryID") == 1 || col("CategoryID") == 4,
            !(col("Quantity") <= 20) && col("CategoryID") == 5,
            col("Price") * (1.0 - col("Discount")) * col("Quantity") > 1e6,
            E(true) && col("Quantity") > 0,
            E(false) || col("Discount") >= 0.05,
        };
        for (const auto& e : fixed) {
            for (std::size_t vs : {std::size_t{1}, std::size_t{2048}}) {
                for (bool sparse : {false, true}) {
                    std::string why;
                    check(vectorized_matches_scalar(e, t, vs, sparse, rng, why), e.to_string() + " " + why);
                }
            }
        }
    }

    // ------------------------------------------------------------- M1c/M1d
    bool close(double a, double b, double rel = 1e-9) {
        if (a == b) return true;
        const double scale = std::max(std::fabs(a), std::fabs(b));
        return std::fabs(a - b) <= rel * scale;
    }

    std::string tag(const std::string& q, int threads, const ExecOptions& o, std::size_t rows) {
        return q + " [rows=" + std::to_string(rows) + " t=" + std::to_string(threads) + " morsel=" +
               std::to_string(o.morsel_size) + " vec=" + std::to_string(o.vector_size) + "]";
    }

    void check_price_stats(const QueryResult& r, const sequential::ScalarAggregateResult& want, const std::string& t) {
        check(r.rows.size() == 1, t + " one row");
        if (r.rows.size() != 1) return;
        check(r.at(0, "COUNT(*)").i == static_cast<std::int64_t>(want.count), t + " count");
        check(close(r.at(0, "SUM(Price)").f, want.sum), t + " sum");
        check(close(r.at(0, "AVG(Price)").f, want.avg), t + " avg");
        if (want.count > 0) {
            check(r.at(0, "MIN(Price)").f == want.min && r.at(0, "MAX(Price)").f == want.max, t + " min/max");
        } else {
            check(r.at(0, "MIN(Price)").f == 0.0 && r.at(0, "MAX(Price)").f == 0.0, t + " empty min/max are 0");
        }
    }

    void check_groups(const QueryResult& r, const std::vector<sequential::GroupResultRow>& want, const std::string& t) {
        check(r.rows.size() == want.size(), t + " group count");
        for (std::size_t g = 0; g < std::min(r.rows.size(), want.size()); ++g) {
            const auto& m = want[g].metrics;
            const bool ok = r.at(g, "CategoryID").i == want[g].category_id &&
                            r.at(g, "COUNT(*)").i == static_cast<std::int64_t>(m.count) &&
                            r.at(g, "SUM(Quantity)").i == m.sum_quantity &&
                            close(r.at(g, "SUM(Price)").f, m.sum_price) &&
                            r.at(g, "MIN(Price)").f == m.min_price && r.at(g, "MAX(Price)").f == m.max_price &&
                            close(r.at(g, "AVG(Price)").f, m.avg_price());
            check(ok, t + " group " + std::to_string(g));
        }
    }

    // Every benchmark query through the generic engine must match the
    // sequential reference operators.
    void run_benchmark_equivalence(const storage::ColumnarTable& t, int threads, ExecOptions opt) {
        omp_set_num_threads(threads);
        sequential::SeqFilter sf(t);
        sequential::SeqAggregator sa(t);
        sequential::SeqGroupBy sg(t);
        const auto& schema = storage::ColumnarTable::schema();
        const std::size_t n = t.row_count();

        for (const auto& q : benchmark_queries()) {
            const std::string tg = tag(q.id, threads, opt, n);
            const auto plan = plan_query(q.plan, schema);
            const QueryResult r = execute(plan, t, opt);
            if (q.id == "Q1") {
                check(plan.sink == SinkKind::METADATA_COUNT, tg + " uses metadata");
                check(r.at(0, "COUNT(*)").i == static_cast<std::int64_t>(n), tg);
            } else if (q.id == "Q2") {
                check(r.is_row_ids && r.row_ids == sf.filter_quantity_and_category(25, 2), tg + " row ids in order");
            } else if (q.id == "Q3") {
                check_price_stats(r, sa.aggregate_price(sf.filter_quantity_gt(25)), tg);
            } else if (q.id == "Q4") {
                check_groups(r, sg.group_by_category_sorted(), tg);
            } else if (q.id == "Q5") {
                const auto sel = sf.filter_category_eq(1);
                check(r.at(0, "COUNT(*)").i == static_cast<std::int64_t>(sel.size()) &&
                      close(r.at(0, "net_sales").f, sa.sum_net_sales(sel)), tg);
            } else if (q.id == "Q6") {
                check(r.at(0, "COUNT(*)").i == static_cast<std::int64_t>(sf.filter_quantity_gt(45).size()), tg);
            } else if (q.id == "Q7") {
                check_price_stats(r, sa.aggregate_price(sf.filter_quantity_and_category(20, 5)), tg);
            } else if (q.id == "Q8") {
                check_groups(r, sg.group_by_category_sorted(sf.filter_quantity_gt(25)), tg);
            } else if (q.id == "Q9") {
                check(close(r.at(0, "net_sales").f, sa.sum_net_sales()), tg);
            } else if (q.id == "Q10") {
                check(r.at(0, "SUM(Quantity)").i == sa.sum_quantity_where_category(4), tg);
            }
        }
    }

    void test_benchmark_queries() {
        std::cout << "[benchmark queries: generic engine vs sequential operators]\n";
        const auto big = make_table(1'000'003);
        const auto tiny = make_table(13);
        const storage::ColumnarTable empty;

        for (int threads : {1, 4, 8}) run_benchmark_equivalence(big, threads, {});
        run_benchmark_equivalence(big, 4, {DEFAULT_VECTOR_SIZE, 4096});
        run_benchmark_equivalence(big, 4, {DEFAULT_VECTOR_SIZE, 777'777});
        run_benchmark_equivalence(big, 4, {256, DEFAULT_MORSEL_SIZE});
        run_benchmark_equivalence(big, 4, {MAX_VECTOR_SIZE, DEFAULT_MORSEL_SIZE});
        run_benchmark_equivalence(big, 4, {1000, 3333});        // vector does not divide morsel
        run_benchmark_equivalence(tiny, 4, {1, 3});
        run_benchmark_equivalence(tiny, 4, {});
        run_benchmark_equivalence(empty, 4, {});
        ExecOptions hashed;
        hashed.dense_group_keys = false;
        run_benchmark_equivalence(big, 4, hashed);
        hashed.morsel_size = 3333;
        run_benchmark_equivalence(big, 8, hashed);
    }

    // Floating-point sums must be bit-identical across thread counts.
    void test_determinism() {
        std::cout << "[determinism across thread counts]\n";
        const auto t = make_table(1'000'003);
        for (const auto& q : benchmark_queries()) {
            omp_set_num_threads(1);
            const auto one = run_query(q.plan, t);
            omp_set_num_threads(8);
            bool same = true;
            for (int rep = 0; rep < 3; ++rep) {
                const auto many = run_query(q.plan, t);
                same = same && many.rows == one.rows && many.row_ids == one.row_ids;
            }
            check(same, q.id + " identical at 1 and 8 threads");
        }
    }

    // Random whole queries vs a brute-force reference built on evaluate_row.
    void test_random_queries() {
        std::cout << "[random queries vs brute-force reference]\n";
        const auto t = make_table(5003, 11);
        const auto& schema = storage::ColumnarTable::schema();
        ExprGen gen(77);
        omp_set_num_threads(4);
        const AggKind kinds[] = {AggKind::COUNT_STAR, AggKind::SUM, AggKind::MIN, AggKind::MAX, AggKind::AVG};
        int failures = 0;
        for (int iter = 0; iter < 300; ++iter) {
            QueryBuilder qb;
            if (iter % 4 != 0) qb.filter(gen.boolean(1 + iter % 3));
            std::vector<E> keys;
            if (iter % 3 != 0) {
                static const char* key_cols[] = {"CategoryID", "Quantity"};
                keys.push_back(col(key_cols[gen.pick(2)]));
                if (iter % 5 == 0) keys.push_back(col("CategoryID") * 2 - 1);
                if (iter % 7 == 0) keys = {col("Quantity") * 200 - 5000};   // negative and >= 4096: hash fallback
                qb.group_by(keys);
            }
            std::vector<AggSpec> aggs;
            const int na = 1 + gen.pick(3);
            for (int a = 0; a < na; ++a) {
                const AggKind k = kinds[gen.pick(5)];
                const E arg = gen.numeric(1 + gen.pick(2));
                AggSpec spec = k == AggKind::COUNT_STAR ? count_star()
                             : k == AggKind::SUM ? sum(arg) : k == AggKind::MIN ? min(arg)
                             : k == AggKind::MAX ? max(arg) : avg(arg);
                aggs.push_back(spec.as("a" + std::to_string(a)));
            }
            qb.aggregate(aggs);
            const LogicalPlan lp = qb.build();

            PhysicalPlan plan;
            try { plan = plan_query(lp, schema); } catch (const BindError&) { ++g_skipped; continue; }
            ExecOptions opt{static_cast<std::size_t>(1 + gen.pick(3000)), static_cast<std::size_t>(1 + gen.pick(2000))};
            opt.dense_group_keys = iter % 2 == 0;
            const QueryResult got = execute(plan, t, opt);

            // Reference: evaluate every row with the scalar evaluator.
            std::map<std::vector<std::int64_t>, std::vector<std::vector<Value>>> groups;   // key -> per-agg row values
            std::vector<std::vector<std::int64_t>> order;
            for (std::size_t r = 0; r < t.row_count(); ++r) {
                const auto row = static_cast<row_id_t>(r);
                if (plan.filter && evaluate_row(*plan.filter, &t, row).i == 0) continue;
                std::vector<std::int64_t> key;
                for (const auto& k : plan.group_keys) key.push_back(evaluate_row(*k, &t, row).i);
                auto [it, inserted] = groups.try_emplace(key, std::vector<std::vector<Value>>(plan.aggregates.size()));
                if (inserted) order.push_back(key);
                for (std::size_t a = 0; a < plan.aggregates.size(); ++a) {
                    const int in = plan.aggregates[a].input;
                    it->second[a].push_back(in < 0 ? Value::int64(1)
                                                   : evaluate_row(*plan.agg_inputs[static_cast<std::size_t>(in)], &t, row));
                }
            }
            if (plan.group_keys.empty() && groups.empty()) {
                groups[{}] = std::vector<std::vector<Value>>(plan.aggregates.size());
                order.push_back({});
            }

            bool ok = got.rows.size() == order.size();
            for (std::size_t g = 0; ok && g < order.size(); ++g) {
                const auto& vals = groups[order[g]];
                const auto& row = got.rows[g];   // first-seen order = table order
                for (std::size_t k = 0; ok && k < plan.group_keys.size(); ++k) ok = row[k].i == order[g][k];
                for (std::size_t a = 0; ok && a < plan.aggregates.size(); ++a) {
                    const auto& agg = plan.aggregates[a];
                    const Value& v = row[plan.group_keys.size() + a];
                    const auto& xs = vals[a];
                    const bool fp = agg.input_type == LogicalType::FLOAT64;
                    std::int64_t cnt = static_cast<std::int64_t>(xs.size());
                    std::uint64_t isum = 0; double fsum = 0;
                    std::int64_t imin = INT64_MAX, imax = INT64_MIN; double fmin = INFINITY, fmax = -INFINITY;
                    for (const auto& x : xs) {
                        isum += static_cast<std::uint64_t>(x.i); fsum += x.f;
                        imin = std::min(imin, x.i); imax = std::max(imax, x.i);
                        fmin = std::min(fmin, x.f); fmax = std::max(fmax, x.f);
                    }
                    switch (agg.kind) {
                        case AggKind::COUNT_STAR: case AggKind::COUNT: ok = v.i == cnt; break;
                        case AggKind::SUM: ok = fp ? close(v.f, fsum, 1e-7) : v.i == static_cast<std::int64_t>(isum); break;
                        case AggKind::MIN: ok = cnt == 0 || (fp ? (v.f == fmin || (fmin != fmin)) : v.i == imin); break;
                        case AggKind::MAX: ok = cnt == 0 || (fp ? (v.f == fmax || (fmax != fmax)) : v.i == imax); break;
                        case AggKind::AVG: {
                            const double total = fp ? fsum : static_cast<double>(static_cast<std::int64_t>(isum));
                            ok = cnt == 0 ? v.f == 0.0 : close(v.f, total / static_cast<double>(cnt), 1e-7);
                            break;
                        }
                    }
                    if (!ok && std::isnan(v.f)) ok = true;   // NaN inputs (0/0) propagate differently through min/max
                }
            }
            if (!ok && failures++ < 5) std::cout << "    " << lp.to_string() << "\n";
            check(ok, "random query " + std::to_string(iter));
        }
    }

    void test_planner_and_results() {
        std::cout << "[planner and result handling]\n";
        const auto& schema = storage::ColumnarTable::schema();
        const auto t = make_table(1000);
        omp_set_num_threads(4);

        auto p = plan_query(QueryBuilder().filter(col("Quantity") > 25).aggregate({sum(col("Price")), max(col("Price")), avg(col("Price"))}).build(), schema);
        check(p.agg_inputs.size() == 1, "identical aggregate inputs are evaluated once");
        check(p.columns_used[2] && p.columns_used[3] && !p.columns_used[4], "scan reads only used columns");
        check(p.explain(schema).find("TableScan[Quantity, Price] -> Filter") == 0, "explain: " + p.explain(schema));

        PlannerOptions no_meta;
        no_meta.metadata_count = false;
        auto scan_count = plan_query(QueryBuilder().aggregate({count_star()}).build(), schema, no_meta);
        check(scan_count.sink == SinkKind::UNGROUPED, "metadata COUNT rule can be disabled");
        check(execute(scan_count, t).at(0, "COUNT(*)").i == 1000, "scanning COUNT(*) is correct");

        auto top = run_query(QueryBuilder().group_by({col("Quantity")}).aggregate({count_star().as("n")})
                                 .order_by({desc("n"), asc("Quantity")}).limit(3).build(), t);
        check(top.rows.size() == 3, "LIMIT 3");
        check(top.rows.size() == 3 && top.rows[0][1].i >= top.rows[1][1].i && top.rows[1][1].i >= top.rows[2][1].i,
              "ORDER BY n DESC");

        auto ids = run_query(QueryBuilder().filter(col("CategoryID") == 3).limit(5).build(), t);
        check(ids.is_row_ids && ids.row_ids.size() == 5, "row-id result with LIMIT");
        auto none = run_query(QueryBuilder().filter(E(1) > 2).aggregate({count_star(), sum(col("Price"))}).build(), t);
        check(none.rows.size() == 1 && none.rows[0][0].i == 0 && none.rows[0][1].f == 0.0, "empty aggregate gives one row of zeros");
        auto none_g = run_query(QueryBuilder().filter(E(false)).group_by({col("CategoryID")}).aggregate({count_star()}).build(), t);
        check(none_g.rows.empty(), "empty GROUP BY gives no rows");

        check(throws_bind_error([&] { (void)plan_query(QueryBuilder().filter(col("Price")).build(), schema); }), "non-BOOL filter rejected");
        check(throws_bind_error([&] { (void)plan_query(QueryBuilder().group_by({col("Price")}).aggregate({count_star()}).build(), schema); }),
              "GROUP BY float rejected");
        check(throws_bind_error([&] { (void)plan_query(QueryBuilder().aggregate({count_star()}).order_by({asc("nope")}).build(), schema); }),
              "ORDER BY unknown output rejected");
        bool threw = false;
        try { (void)execute(p, t, {0, 100}); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "vector size 0 rejected");
        threw = false;
        try { (void)execute(p, t, {MAX_VECTOR_SIZE + 1, 100}); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "vector size above 65536 rejected");
    }

} // namespace

int main() {
    test_schema_and_chunks();
    test_binder();
    test_vectorized_expressions();
    test_planner_and_results();
    test_benchmark_queries();
    test_determinism();
    test_random_queries();

    std::cout << "random queries skipped (did not bind): " << g_skipped << "/300\n";
    std::cout << (g_checks - g_failures) << "/" << g_checks << " checks passed\n";
    return g_failures == 0 ? 0 : 1;
}
