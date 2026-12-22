// Tests for the query layer (layer 2) and the vectorized pipeline executor.
// Exit code 0 = all checks passed.

#include "pqe/common/logical_type.hpp"
#include "pqe/layer1_storage/columnar_table.hpp"
#include "pqe/layer2_planner/binder.hpp"
#include "pqe/layer2_planner/expression.hpp"
#include "pqe/layer3_execution/pipeline/data_chunk.hpp"
#include "pqe/layer3_execution/pipeline/expression_executor.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

    using namespace pqe;
    using namespace pqe::execution::pipeline;
    using namespace pqe::query;

    int g_failures = 0;
    int g_checks = 0;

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

} // namespace

int main() {
    test_schema_and_chunks();
    test_binder();
    test_vectorized_expressions();

    std::cout << (g_checks - g_failures) << "/" << g_checks << " checks passed\n";
    return g_failures == 0 ? 0 : 1;
}
