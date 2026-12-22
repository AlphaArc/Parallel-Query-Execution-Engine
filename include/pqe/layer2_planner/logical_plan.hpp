#pragma once

// Logical plans and the query builder.
//
//     using namespace pqe::query;
//     auto plan = QueryBuilder()
//                     .filter(col("Quantity") > 25)
//                     .group_by({col("CategoryID")})
//                     .aggregate({count_star(), sum(col("Quantity")), avg(col("Price"))})
//                     .order_by({asc("CategoryID")})
//                     .build();
//
// A plan is a single-table query: Scan -> Filter -> (Aggregate) -> OrderBy -> Limit.
// With no aggregate and no GROUP BY, the result is the matching row ids.
// Plans are unbound; planner.hpp binds them against a table schema.

#include "pqe/layer2_planner/expression.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace pqe::query {

    enum class AggKind : std::uint8_t { COUNT_STAR, COUNT, SUM, MIN, MAX, AVG };

    struct AggSpec {
        AggKind kind{AggKind::COUNT_STAR};
        ExprPtr arg;            // null for COUNT(*)
        std::string name;       // output column name; default "SUM(Price)" etc.

        // Renames the output column.
        [[nodiscard]] AggSpec as(std::string alias) const {
            AggSpec copy = *this;
            copy.name = std::move(alias);
            return copy;
        }
    };

    [[nodiscard]] AggSpec count_star();
    [[nodiscard]] AggSpec count(const E& arg);
    [[nodiscard]] AggSpec sum(const E& arg);
    [[nodiscard]] AggSpec min(const E& arg);
    [[nodiscard]] AggSpec max(const E& arg);
    [[nodiscard]] AggSpec avg(const E& arg);

    [[nodiscard]] const char* agg_name(AggKind kind) noexcept;

    // ORDER BY refers to output columns by name (case-insensitive).
    struct OrderKey {
        std::string column;
        bool ascending{true};
    };

    [[nodiscard]] inline OrderKey asc(std::string column) { return {std::move(column), true}; }
    [[nodiscard]] inline OrderKey desc(std::string column) { return {std::move(column), false}; }

    struct LogicalPlan {
        ExprPtr filter;                     // null = no filter
        std::vector<ExprPtr> group_by;
        std::vector<AggSpec> aggregates;
        std::vector<OrderKey> order_by;
        std::optional<std::size_t> limit;

        [[nodiscard]] bool is_aggregate() const noexcept { return !group_by.empty() || !aggregates.empty(); }
        [[nodiscard]] std::string to_string() const;
    };

    class QueryBuilder {
    public:
        // Several filter() calls are combined with AND.
        QueryBuilder& filter(const E& predicate);
        QueryBuilder& group_by(const std::vector<E>& keys);
        QueryBuilder& aggregate(const std::vector<AggSpec>& aggs);
        QueryBuilder& order_by(const std::vector<OrderKey>& keys);
        QueryBuilder& limit(std::size_t n);

        [[nodiscard]] LogicalPlan build() const { return plan_; }

    private:
        LogicalPlan plan_;
    };

} // namespace pqe::query
