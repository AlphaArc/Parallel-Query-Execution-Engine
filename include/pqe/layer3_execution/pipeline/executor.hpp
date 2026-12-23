#pragma once

// Morsel-driven, vectorized pipeline executor for PhysicalPlans.
//
// OpenMP threads take morsels (default 100,000 rows) from a shared counter
// (schedule(dynamic, 1)), cut each morsel into vectors (default 2048 rows),
// run the filter on each vector and push the surviving rows into the sink.
//
// Determinism: every sink keeps one partial result per morsel and combines
// them in morsel order, so results (including floating-point sums) are
// identical for every thread count and every run, given the morsel size.

#include "pqe/layer1_storage/columnar_table.hpp"
#include "pqe/layer2_planner/logical_plan.hpp"
#include "pqe/layer2_planner/planner.hpp"
#include "pqe/layer3_execution/pipeline/data_chunk.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace pqe::execution::pipeline {

    struct ExecOptions {
        std::size_t vector_size{DEFAULT_VECTOR_SIZE};   // 1 .. MAX_VECTOR_SIZE
        std::size_t morsel_size{DEFAULT_MORSEL_SIZE};
        // GROUP BY on one integer key: look keys in [0, DENSE_GROUP_LIMIT)
        // up in a direct array (16 KiB, stays in L1) instead of hashing them.
        bool dense_group_keys{true};
    };

    inline constexpr std::size_t DENSE_GROUP_LIMIT = 4096;

    struct QueryResult {
        std::vector<query::OutputColumn> columns;
        std::vector<std::vector<query::Value>> rows;   // aggregate results
        std::vector<row_id_t> row_ids;                 // ROW_IDS plans only
        bool is_row_ids{false};

        [[nodiscard]] std::size_t row_count() const noexcept { return is_row_ids ? row_ids.size() : rows.size(); }

        // Value of output column `name` in `row` (case-sensitive); throws if absent.
        [[nodiscard]] const query::Value& at(std::size_t row, const std::string& name) const;

        // Text table, at most `max_rows` rows.
        [[nodiscard]] std::string to_string(std::size_t max_rows = 20) const;
    };

    // Runs a planned query. Uses the current OpenMP thread count.
    [[nodiscard]] QueryResult execute(const query::PhysicalPlan& plan, const storage::ColumnarTable& table,
                                      const ExecOptions& options = {});

    // Convenience: plan (with default planner options) and run.
    [[nodiscard]] QueryResult run_query(const query::LogicalPlan& plan, const storage::ColumnarTable& table,
                                        const ExecOptions& options = {});

} // namespace pqe::execution::pipeline
