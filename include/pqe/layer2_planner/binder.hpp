#pragma once

// Binder: turns an unbound expression tree into a bound one.
//
//  - resolves column names to schema indices (case-insensitive);
//  - assigns every node a result type using fixed promotion rules;
//  - inserts explicit CAST nodes, so the executor never decides types per row;
//  - folds constant subtrees into literals;
//  - gives each computed node a scratch slot for its output buffer.
//
// Type rules
//  - arithmetic: INT op INT -> INT64; anything with a float -> FLOAT64;
//    division always -> FLOAT64; BOOL operands are rejected;
//  - comparison: equal types compare as-is; a literal that converts exactly
//    to the other side's type takes that type (so `Quantity > 25` stays
//    INT32 and `Price > 1000.5` stays FLOAT32); otherwise INT64 if both are
//    integers, else FLOAT64; result BOOL;
//  - AND / OR / NOT: BOOL operands only.

#include "pqe/common/types.hpp"
#include "pqe/layer1_storage/columnar_table.hpp"
#include "pqe/layer1_storage/schema.hpp"
#include "pqe/layer2_planner/expression.hpp"

#include <span>
#include <stdexcept>
#include <vector>

namespace pqe::query {

    class BindError : public std::runtime_error {
    public:
        using std::runtime_error::runtime_error;
    };

    // Binds several expressions with one shared slot numbering and one
    // shared set of used columns (a query binds its filter and its aggregate
    // inputs with the same Binder).
    class Binder {
    public:
        explicit Binder(const storage::Schema& schema);

        [[nodiscard]] ExprPtr bind(const ExprPtr& expr);

        [[nodiscard]] int num_slots() const noexcept { return next_slot_; }
        [[nodiscard]] const std::vector<bool>& columns_used() const noexcept { return columns_used_; }

    private:
        ExprPtr bind_node(const Expr& e);
        ExprPtr cast_to(ExprPtr child, LogicalType target);
        ExprPtr finish(Expr e);   // assigns a slot or folds constants

        const storage::Schema& schema_;
        std::vector<bool> columns_used_;
        int next_slot_{0};
    };

    // Converts a scalar to another type with the same rules as the CAST kernel.
    [[nodiscard]] Value cast_value(const Value& v, LogicalType target) noexcept;

    // Scalar reference evaluator: the value of a bound expression on one row.
    // Slow and simple on purpose; tests compare the vectorized executor to it.
    // `table` may be null when the expression has no column references.
    [[nodiscard]] Value evaluate_row(const Expr& bound, const storage::ColumnarTable* table, row_id_t row);

    // Same, with column i of the bound expression read from values[i]. Used for
    // expressions over aggregate results, so NULL inputs follow SQL's
    // three-valued logic.
    [[nodiscard]] Value evaluate_values(const Expr& bound, std::span<const Value> values);

} // namespace pqe::query
