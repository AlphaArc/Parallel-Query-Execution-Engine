#pragma once

// Expression trees.
//
// Expressions are built with a small C++ DSL:
//
//     using namespace pqe::query;
//     auto pred = col("Quantity") > 25 && col("CategoryID") == 2;
//     auto net  = col("Price") * (1.0 - col("Discount")) * col("Quantity");
//
// A freshly built tree is *unbound*: columns are names and nodes have no
// result type. bind() (binder.hpp) produces a bound copy that the vectorized
// executor and the scalar reference evaluator can run.

#include "pqe/common/logical_type.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace pqe::query {

    // A single typed scalar. Integers and booleans live in `i`, floating-point
    // values in `f` (a FLOAT32 value is stored as the double of that float).
    struct Value {
        LogicalType type{LogicalType::INT64};
        // SQL NULL. Table columns never hold NULLs; the only source is an
        // aggregate over zero rows (SUM, MIN, MAX, AVG). The payload is then 0.
        bool null{false};
        std::int64_t i{0};
        double f{0.0};

        static Value null_of(LogicalType t) { return {t, true, 0, 0.0}; }
        static Value int32(std::int32_t v) { return {LogicalType::INT32, false, v, 0.0}; }
        static Value int64(std::int64_t v) { return {LogicalType::INT64, false, v, 0.0}; }
        static Value float32(float v) { return {LogicalType::FLOAT32, false, 0, static_cast<double>(v)}; }
        static Value float64(double v) { return {LogicalType::FLOAT64, false, 0, v}; }
        static Value boolean(bool v) { return {LogicalType::BOOL, false, v ? 1 : 0, 0.0}; }

        [[nodiscard]] double as_double() const noexcept {
            return is_floating(type) ? f : static_cast<double>(i);
        }
        [[nodiscard]] bool operator==(const Value& o) const noexcept {
            return type == o.type && null == o.null && i == o.i && (f == o.f || (f != f && o.f != o.f));
        }
        [[nodiscard]] std::string to_string() const;
    };

    enum class ExprKind : std::uint8_t { COLUMN, LITERAL, COMPARE, AND, OR, NOT, ARITH, CAST };
    enum class CompareOp : std::uint8_t { EQ, NE, LT, LE, GT, GE };
    enum class ArithOp : std::uint8_t { ADD, SUB, MUL, DIV };

    struct Expr;
    using ExprPtr = std::shared_ptr<const Expr>;

    struct Expr {
        ExprKind kind{ExprKind::LITERAL};
        CompareOp cmp{CompareOp::EQ};       // COMPARE
        ArithOp arith{ArithOp::ADD};        // ARITH
        std::string column_name;            // COLUMN
        std::size_t column_index{0};        // COLUMN, set by the binder
        Value literal;                      // LITERAL
        std::vector<ExprPtr> children;

        // Set by the binder. For an unbound CAST, `type` is the target type.
        LogicalType type{LogicalType::INT64};
        bool bound{false};
        int slot{-1};                       // scratch buffer index (bound, non-leaf)

        [[nodiscard]] std::string to_string() const;
    };

    // Structural equality of two unbound expressions (column names compare
    // case-insensitively, literals by exact type and value). to_string() is for
    // display only: it rounds literals, so it must not be used as an identity.
    [[nodiscard]] bool same_expr(const Expr& a, const Expr& b) noexcept;

    // Value-semantic handle used to build expressions with operators.
    class E {
    public:
        // Explicit: an implicit ExprPtr -> E conversion would let the
        // operators below hijack expressions like `!ptr` on shared_ptrs.
        explicit E(ExprPtr p) : ptr_(std::move(p)) {}
        E(int v);                                              // NOLINT
        E(std::int64_t v);                                     // NOLINT
        E(double v);                                           // NOLINT
        E(float v);                                            // NOLINT
        E(bool v);                                             // NOLINT

        [[nodiscard]] const ExprPtr& ptr() const noexcept { return ptr_; }
        operator ExprPtr() const { return ptr_; }              // NOLINT
        [[nodiscard]] std::string to_string() const { return ptr_->to_string(); }

    private:
        ExprPtr ptr_;
    };

    [[nodiscard]] E col(std::string name);
    [[nodiscard]] E lit(Value v);
    [[nodiscard]] E cast(E e, LogicalType target);

    [[nodiscard]] E compare(CompareOp op, E a, E b);
    [[nodiscard]] E arith(ArithOp op, E a, E b);

    [[nodiscard]] E operator==(E a, E b);
    [[nodiscard]] E operator!=(E a, E b);
    [[nodiscard]] E operator<(E a, E b);
    [[nodiscard]] E operator<=(E a, E b);
    [[nodiscard]] E operator>(E a, E b);
    [[nodiscard]] E operator>=(E a, E b);
    [[nodiscard]] E operator&&(E a, E b);
    [[nodiscard]] E operator||(E a, E b);
    [[nodiscard]] E operator!(E a);
    [[nodiscard]] E operator+(E a, E b);
    [[nodiscard]] E operator-(E a, E b);
    [[nodiscard]] E operator*(E a, E b);
    [[nodiscard]] E operator/(E a, E b);

    [[nodiscard]] const char* op_symbol(CompareOp op) noexcept;
    [[nodiscard]] const char* op_symbol(ArithOp op) noexcept;

    // Typed access to a Value's payload (T is the storage type of v.type).
    template <class T>
    [[nodiscard]] T value_get(const Value& v) noexcept {
        if constexpr (std::is_floating_point_v<T>) return static_cast<T>(v.f);
        else return static_cast<T>(v.i);
    }

    template <class T>
    [[nodiscard]] Value value_from(T x) noexcept {
        Value v;
        v.type = logical_type_of_v<T>;
        if constexpr (std::is_floating_point_v<T>) v.f = static_cast<double>(x);
        else v.i = static_cast<std::int64_t>(x);
        return v;
    }

} // namespace pqe::query
