// Tests for the query layer (layer 2) and the vectorized pipeline executor.
// Exit code 0 = all checks passed.

#include "pqe/common/logical_type.hpp"
#include "pqe/layer1_storage/columnar_table.hpp"
#include "pqe/layer3_execution/pipeline/data_chunk.hpp"

#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

    using namespace pqe;
    using namespace pqe::execution::pipeline;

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

} // namespace

int main() {
    test_schema_and_chunks();

    std::cout << (g_checks - g_failures) << "/" << g_checks << " checks passed\n";
    return g_failures == 0 ? 0 : 1;
}
