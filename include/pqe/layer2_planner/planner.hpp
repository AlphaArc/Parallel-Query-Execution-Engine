#pragma once

// Planner: binds a LogicalPlan against a schema and produces a PhysicalPlan.
//
// M1 plans are a single pipeline:
//     TableScan(columns used) -> Filter(predicate) -> Sink
// followed by HAVING, ORDER BY, LIMIT and the SELECT list on the result. The sink is one of:
//     ROW_IDS         no aggregates: emit matching row ids in table order
//     UNGROUPED       aggregates without GROUP BY
//     GROUPED         hash aggregation
//     METADATA_COUNT  COUNT(*) with no filter: answered from the row count
//
// Rules applied (no cost model):
//   1. column pruning: the scan only reads columns some expression uses;
//   2. COUNT(*) without a filter is a metadata lookup (can be disabled);
//   3. identical aggregate inputs are evaluated once per vector;
//   4. late materialization: a SELECT list over table columns is evaluated
//      only for the rows left after the filter, ORDER BY and LIMIT.

#include "pqe/layer1_storage/schema.hpp"
#include "pqe/layer2_planner/binder.hpp"
#include "pqe/layer2_planner/logical_plan.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace pqe::query {

    // Group keys are packed into a fixed-size array, so their number is capped.
    inline constexpr std::size_t MAX_GROUP_KEYS = 4;

    enum class SinkKind : std::uint8_t { ROW_IDS, UNGROUPED, GROUPED, METADATA_COUNT };

    struct BoundAggregate {
        AggKind kind{AggKind::COUNT_STAR};
        int input{-1};                       // index into PhysicalPlan::agg_inputs; -1 = none
        LogicalType input_type{LogicalType::INT64};   // accumulator type: INT64 or FLOAT64
        LogicalType output_type{LogicalType::INT64};
        std::string name;
    };

    struct OutputColumn {
        std::string name;
        LogicalType type;
    };

    struct PhysicalPlan {
        SinkKind sink{SinkKind::ROW_IDS};
        ExprPtr filter;                      // bound BOOL expression, or null
        std::vector<ExprPtr> group_keys;     // bound, each INT64
        std::vector<LogicalType> group_key_types;   // type before the INT64 cast (for output)
        std::vector<ExprPtr> agg_inputs;     // bound, each INT64 or FLOAT64, deduplicated
        std::vector<BoundAggregate> aggregates;

        std::vector<OutputColumn> output;    // group keys first, then aggregates
        std::vector<OutputColumn> stage;     // aggregation output, before the SELECT list
        ExprPtr having;                      // bound over `stage`, or null
        std::vector<ExprPtr> projections;    // bound over `stage` or the table; empty = none
        // Sort key: `expr` if set (bound like projections), else column of `stage`.
        struct Order { std::size_t column; bool ascending; ExprPtr expr; };
        std::vector<Order> order_by;
        std::optional<std::size_t> limit;

        int num_slots{0};
        std::vector<bool> columns_used;

        [[nodiscard]] std::string explain(const storage::Schema& schema) const;
    };

    struct PlannerOptions {
        bool metadata_count{true};           // rule 2
    };

    // Throws BindError for invalid queries.
    [[nodiscard]] PhysicalPlan plan_query(const LogicalPlan& plan, const storage::Schema& schema,
                                          const PlannerOptions& options = {});

} // namespace pqe::query
