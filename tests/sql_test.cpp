// Tests for the SQL front end: parsing, HAVING / SELECT list / ORDER BY
// evaluation, NULL results and error messages. Exit code 0 = all passed.
// scripts/fuzz_duckdb.py compares random queries with DuckDB.

#include "pqe/layer2_planner/benchmark_queries.hpp"
#include "pqe/layer2_planner/binder.hpp"
#include "pqe/layer2_planner/planner.hpp"
#include "pqe/layer2_planner/sql_parser.hpp"
#include "pqe/layer3_execution/pipeline/executor.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

    using namespace pqe;
    using namespace pqe::query;
    using execution::pipeline::ExecOptions;
    using execution::pipeline::QueryResult;

    int g_checks = 0;
    int g_failures = 0;

    void check(bool ok, const std::string& what) {
        ++g_checks;
        if (!ok) { ++g_failures; std::cout << "  [FAIL] " << what << "\n"; }
    }

    const storage::Schema& schema() { return storage::ColumnarTable::schema(); }

    storage::ColumnarTable make_table(std::size_t rows) {
        storage::ColumnarTable t;
        std::mt19937 rng(7);
        for (std::size_t i = 0; i < rows; ++i) {
            const auto r = [&](std::uint32_t n) { return static_cast<std::int32_t>(rng() % n); };
            t.push_back(static_cast<std::int32_t>(i + 1), r(1000) + 1, r(50) + 1, static_cast<float>(r(100000)) / 100.0f + 1.0f,
                        static_cast<float>(r(11)) / 100.0f, r(7) + 1, "R");
        }
        return t;
    }

    QueryResult run(const std::string& sql, const storage::ColumnarTable& t, const ExecOptions& o = {}) {
        return execution::pipeline::run_query(parse_sql(sql, schema()), t, o);
    }

    bool same_rows(const QueryResult& a, const QueryResult& b) { return a.rows == b.rows; }

    // The parsed WHERE clause, printed with explicit parentheses.
    std::string where(const std::string& expr) {
        return parse_sql("SELECT * FROM lineitem WHERE " + expr, schema()).filter->to_string();
    }

    void test_expressions() {
        std::cout << "[expression grammar]\n";
        const std::vector<std::pair<std::string, std::string>> cases = {
            {"Quantity > 1 OR Quantity > 2 AND Quantity > 3", "((Quantity > 1) OR ((Quantity > 2) AND (Quantity > 3)))"},
            {"NOT Quantity = 1 AND TRUE", "((NOT (Quantity = 1)) AND true)"},
            {"NOT NOT Quantity = 1", "(Quantity = 1)"},
            {"Quantity + 2 * 3 - 4 > 0", "(((Quantity + (2 * 3)) - 4) > 0)"},
            {"Price / 2 / 5 < 1", "(((Price / 2) / 5) < 1)"},
            {"(Quantity + 2) * 3 != 9", "(((Quantity + 2) * 3) <> 9)"},
            {"Quantity > -5", "(Quantity > -5)"},
            {"Quantity - -5 > 0", "((Quantity - -5) > 0)"},
            {"-Quantity < +3", "((-1 * Quantity) < 3)"},
            {"Quantity BETWEEN 1 AND 5 AND Price > 2", "(((Quantity >= 1) AND (Quantity <= 5)) AND (Price > 2))"},
            {"Quantity NOT BETWEEN 1 AND 5", "(NOT ((Quantity >= 1) AND (Quantity <= 5)))"},
            {"Quantity IN (1)", "(Quantity = 1)"},
            {"Quantity NOT IN (1, 2, 3)", "(NOT ((Quantity = 1) OR ((Quantity = 2) OR (Quantity = 3))))"},
            {"(Quantity > 1) = FALSE", "((Quantity > 1) = false)"},
            {"CAST(Quantity AS DOUBLE) >= .5", "(CAST(Quantity AS FLOAT64) >= 0.5)"},
            {"\"Quantity\" <= 1.5e1 -- comment\n", "(Quantity <= 15)"},
        };
        for (const auto& [in, want] : cases) {
            const std::string got = where(in);
            check(got == want, in + " parsed as " + got);
        }
        const auto literal = [](const std::string& s) {
            return parse_sql("SELECT " + s + " FROM lineitem", schema()).projections[0].expr->literal;
        };
        check(literal("2147483647") == Value::int32(2147483647), "INT32 literal");
        check(literal("2147483648") == Value::int64(2147483648LL), "INT64 literal");
        check(literal("-9223372036854775808") == Value::int64(INT64_MIN), "smallest INT64 literal");
        check(literal("1.0") == Value::float64(1.0), "1.0 is FLOAT64");
        const Value big = literal("123456.789012345");
        check(big.f == 123456.789012345, "decimal literals keep full precision");
    }

    void test_benchmark_queries(const storage::ColumnarTable& t) {
        std::cout << "[Q1-Q10 as SQL]\n";
        const std::string stats = "COUNT(*), SUM(Price), AVG(Price), MIN(Price), MAX(Price)";
        const std::string by_cat = "SELECT CategoryID, COUNT(*), SUM(Quantity), SUM(Price), MIN(Price), MAX(Price), AVG(Price) FROM lineitem ";
        const std::string net = "SUM(Price * (1.0 - Discount) * Quantity)";
        const std::vector<std::string> sql = {
            "SELECT COUNT(*) FROM lineitem",
            "SELECT TransactionID FROM lineitem WHERE Quantity > 25 AND CategoryID = 2",
            "SELECT " + stats + " FROM lineitem WHERE Quantity > 25",
            by_cat + "GROUP BY CategoryID ORDER BY CategoryID",
            "SELECT COUNT(*), " + net + " FROM lineitem WHERE CategoryID = 1",
            "SELECT COUNT(*) FROM lineitem WHERE Quantity > 45",
            "SELECT " + stats + " FROM lineitem WHERE Quantity > 20 AND CategoryID = 5",
            by_cat + "WHERE Quantity > 25 GROUP BY 1 ORDER BY 1",
            "SELECT " + net + " AS net_sales FROM lineitem",
            "SELECT SUM(Quantity) FROM lineitem WHERE CategoryID = 4",
        };
        const auto built = benchmark_queries();
        for (std::size_t i = 0; i < sql.size(); ++i) {
            const auto want = execution::pipeline::run_query(built[i].plan, t);
            for (int threads : {1, 4}) {
                omp_set_num_threads(threads);
                const auto got = run(sql[i], t);
                bool ok = got.rows.size() == want.row_count();
                if (want.is_row_ids) {
                    for (std::size_t r = 0; ok && r < got.rows.size(); ++r) ok = got.rows[r][0].i == t.transaction_ids()[want.row_ids[r]];
                } else {
                    ok = ok && same_rows(got, want);     // bit-identical
                }
                check(ok, built[i].id + " as SQL matches the builder plan, threads " + std::to_string(threads));
            }
        }
    }

    void test_select_list(const storage::ColumnarTable& t) {
        std::cout << "[SELECT list, HAVING, ORDER BY, LIMIT]\n";
        omp_set_num_threads(4);
        auto r = run("SELECT * FROM sales LIMIT 3", t);
        check(r.columns.size() == 6 && r.rows.size() == 3 && r.rows[2][0].i == 3, "SELECT * with LIMIT keeps table order");

        r = run("select Quantity * 2 as q2, Price p from LINEITEM where categoryid = 3 order by p desc, TransactionID limit 5;", t);
        bool ok = r.rows.size() == 5 && r.columns[0].name == "q2" && r.columns[1].name == "p";
        for (std::size_t i = 1; ok && i < 5; ++i) ok = r.rows[i - 1][1].f >= r.rows[i][1].f;
        float top = 0.0f;
        for (std::size_t i = 0; i < t.row_count(); ++i) if (t.category_ids()[i] == 3) top = std::max(top, t.prices()[i]);
        check(ok && r.rows[0][1].f == static_cast<double>(top), "ORDER BY alias DESC finds the largest prices");

        r = run("SELECT CategoryID + 10 AS k, SUM(Quantity) / COUNT(*) AS mean, AVG(Quantity) FROM lineitem "
                "GROUP BY CategoryID ORDER BY k DESC", t);
        ok = r.rows.size() == 7 && r.rows[0][0].i == 17 && r.rows[6][0].i == 11;
        for (const auto& row : r.rows) ok = ok && row[1].f == row[2].f;
        check(ok, "expressions over group keys and aggregates");

        const auto all = run("SELECT CategoryID, COUNT(*) FROM lineitem GROUP BY CategoryID ORDER BY COUNT(*) DESC, 1", t);
        const std::int64_t cut = all.rows[2][1].i;
        r = run("SELECT CategoryID FROM lineitem GROUP BY CategoryID HAVING COUNT(*) >= " + std::to_string(cut) + " ORDER BY COUNT(*) DESC, 1", t);
        ok = r.rows.size() >= 3;
        for (std::size_t i = 0; ok && i < 3; ++i) ok = r.rows[i][0] == all.rows[i][0];
        check(ok, "HAVING and ORDER BY on an aggregate that is not selected");

        check(run("SELECT Quantity - 1 AS q0 FROM lineitem GROUP BY q0", t).rows.size() == 50, "GROUP BY an output name");
        check(run("SELECT Quantity FROM lineitem GROUP BY Quantity, CategoryID", t).rows.size() == 350, "keys need not be selected");
        check(run("SELECT Quantity > 25 FROM lineitem GROUP BY 1", t).rows.size() == 2, "GROUP BY a BOOL expression");
        check(run("SELECT 1 + 1 FROM lineitem LIMIT 2", t).rows == std::vector<std::vector<Value>>(2, {Value::int64(2)}), "constant SELECT list");
        check(run("SELECT * FROM lineitem LIMIT 0", t).rows.empty(), "LIMIT 0");
        check(parse_sql("SELECT SUM(Price), sum( price ) / 2 FROM lineitem", schema()).aggregates.size() == 1, "repeated aggregates computed once");

        // Regression: literals that print alike are different expressions.
        r = run("SELECT SUM(Price * 1.0000001), SUM(Price * 1.0000002) FROM lineitem", t);
        check(r.rows[0][0].f < r.rows[0][1].f, "aggregates with nearly equal literals stay separate");

        // 0/0 is NaN; it must sort last instead of breaking the sort.
        r = run("SELECT (Quantity - 1) / (Quantity - 1) AS x FROM lineitem ORDER BY x", t);
        check(r.rows.front()[0].f == 1.0 && std::isnan(r.rows.back()[0].f), "NaN sorts last");

        for (std::size_t vs : {1u, 7u, 2048u}) {
            const std::string q = "SELECT CategoryID, SUM(Quantity) FROM lineitem WHERE Quantity IN (1, 5, 9) GROUP BY 1 HAVING SUM(Quantity) > 10 ORDER BY 2, 1";
            check(same_rows(run(q, t, {vs, 333}), run(q, t)), "same result with vector size " + std::to_string(vs));
        }
    }

    void test_nulls(const storage::ColumnarTable& t) {
        std::cout << "[NULL]\n";
        const std::string none = " FROM lineitem WHERE Quantity > 1000";
        const auto r = run("SELECT COUNT(*), SUM(Price), MIN(Quantity), AVG(Price), SUM(Quantity) + 1, SUM(Quantity) > 1, "
                           "SUM(Quantity) > 1 AND FALSE, SUM(Quantity) > 1 OR TRUE, NOT SUM(Quantity) > 1" + none, t);
        const auto& row = r.rows.at(0);
        check(!row[0].null && row[0].i == 0, "COUNT(*) of nothing is 0");
        for (std::size_t c : {1u, 2u, 3u, 4u, 5u, 8u}) check(row[c].null, "column " + std::to_string(c) + " is NULL");
        check(row[6] == Value::boolean(false) && row[7] == Value::boolean(true), "three-valued AND / OR");
        check(run("SELECT COUNT(*)" + none + " HAVING SUM(Price) > 0", t).rows.empty(), "HAVING NULL drops the row");
        check(run("SELECT CategoryID, SUM(Price)" + none + " GROUP BY 1", t).rows.empty(), "no groups for no rows");
        check(run("SELECT SUM(Price) FROM lineitem", storage::ColumnarTable{}).rows.at(0)[0].null, "empty table");
    }

    void test_errors(const storage::ColumnarTable& t) {
        std::cout << "[errors]\n";
        const std::vector<std::pair<std::string, std::string>> cases = {
            {"", "expected SELECT"},
            {"SELECT", "expected an expression"},
            {"SELECT Price", "expected FROM"},
            {"SELECT Price FROM orders", "unknown table"},
            {"SELECT Price FROM lineitem WHERE", "expected an expression"},
            {"SELECT Price FROM lineitem extra", "unexpected 'extra'"},
            {"SELECT (Price FROM lineitem", "expected ')'"},
            {"SELECT * FROM lineitem WHERE 1 < Quantity < 3", "chained"},
            {"SELECT * FROM lineitem WHERE SUM(Price) > 1", "not allowed in WHERE"},
            {"SELECT SUM(Price) FROM lineitem GROUP BY 1", "not allowed in GROUP BY"},
            {"SELECT SUM(MAX(Price)) FROM lineitem", "nested"},
            {"SELECT Price, COUNT(*) FROM lineitem", "must be in GROUP BY"},
            {"SELECT * FROM lineitem GROUP BY CategoryID", "must be in GROUP BY"},
            {"SELECT Price FROM lineitem HAVING Price > 1", "HAVING needs"},
            {"SELECT Price FROM lineitem ORDER BY 2", "not in the SELECT list"},
            {"SELECT Price FROM lineitem LIMIT -1", "LIMIT needs"},
            {"SELECT Price FROM lineitem LIMIT 5 OFFSET 2", "OFFSET"},
            {"SELECT Price FROM lineitem WHERE StoreRegion = 'East'", "string literals"},
            {"SELECT DISTINCT Price FROM lineitem", "DISTINCT"},
            {"SELECT MEDIAN(Price) FROM lineitem", "unknown function"},
            {"SELECT CAST(Price AS INTEGER) FROM lineitem", "CAST supports"},
            {"SELECT 99999999999999999999 FROM lineitem", "out of range"},
            {"SELECT 12abc FROM lineitem", "malformed number"},
            {"SELECT @ FROM lineitem", "unexpected character"},
            {"SELECT \"Price FROM lineitem", "unterminated"},
            {"SELECT Nope FROM lineitem", "unknown column"},
            {"SELECT Price FROM lineitem WHERE Price", "must be a BOOL"},
            {"SELECT COUNT(*) FROM lineitem GROUP BY Price", "floating-point"},
            {"SELECT COUNT(*) FROM lineitem HAVING COUNT(*)", "must be a BOOL"},
            {"SELECT " + std::string(5000, '(') + "1", "nested too deeply"},
            {"SELECT 1" + [] { std::string s; for (int i = 0; i < 5000; ++i) s += "+1"; return s; }() + " FROM lineitem", "operators"},
        };
        for (const auto& [sql, want] : cases) {
            std::string got = "no error";
            try { (void)run(sql, t); } catch (const ParseError& e) { got = e.what(); } catch (const BindError& e) { got = e.what(); }
            check(got.find(want) != std::string::npos, sql.substr(0, 60) + " -> " + got);
        }
        std::size_t position = 0;
        try { (void)parse_sql("SELECT Price FROM lineitem WHERE Price > > 1", schema()); }
        catch (const ParseError& e) { position = e.position(); }
        check(position == 41, "error position points at the bad token");

        // The largest accepted shapes must not overflow the stack.
        std::string deep = std::string(60, '(') + "Quantity" + std::string(60, ')');
        std::string chain = "Quantity";
        for (int i = 0; i < 250; ++i) chain += " + 1";
        std::string list = "0";
        for (int i = 1; i < 1000; ++i) list += "," + std::to_string(i);
        check(run("SELECT " + deep + ", " + chain + " FROM lineitem WHERE Quantity IN (" + list + ") LIMIT 1", t).rows.size() == 1, "large expressions run");
    }

    void test_split() {
        std::cout << "[script splitting]\n";
        const auto s = split_statements("SELECT 1; -- a; b\n ;\nSELECT \"x;y\"; SELECT 2 -- end");
        check(s.size() == 3 && s[0] == "SELECT 1" && s[1].find("\"x;y\"") != std::string::npos, "semicolons in quotes and comments");
        check(split_statements(" ; -- nothing\n").empty(), "empty script");
    }

} // namespace

int main() {
    const auto t = make_table(20000);
    test_expressions();
    test_benchmark_queries(t);
    test_select_list(t);
    test_nulls(t);
    test_errors(t);
    test_split();
    std::cout << (g_checks - g_failures) << "/" << g_checks << " checks passed\n";
    return g_failures == 0 ? 0 : 1;
}
