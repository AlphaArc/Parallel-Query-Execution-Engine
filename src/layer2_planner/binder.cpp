#include "pqe/layer2_planner/binder.hpp"

#include "pqe/common/convert.hpp"

#include <cstdint>
#include <string>

namespace pqe::query {

    Value cast_value(const Value& v, LogicalType target) noexcept {
        return dispatch_type(v.type, [&](auto from_tag) {
            using From = typename decltype(from_tag)::type;
            const From x = value_get<From>(v);
            return dispatch_type(target, [&](auto to_tag) {
                using To = typename decltype(to_tag)::type;
                return value_from<To>(convert<From, To>(x));
            });
        });
    }

    namespace {

        bool converts_exactly(const Value& v, LogicalType target) noexcept {
            return cast_value(cast_value(v, target), v.type) == v;
        }

        std::int64_t wrap(std::uint64_t x) noexcept { return static_cast<std::int64_t>(x); }

        bool compare_values(CompareOp op, const Value& a, const Value& b) noexcept {
            // Children have the same type after binding.
            const bool fp = is_floating(a.type);
            auto cmp = [&](auto x, auto y) {
                switch (op) {
                    case CompareOp::EQ: return x == y;
                    case CompareOp::NE: return x != y;
                    case CompareOp::LT: return x < y;
                    case CompareOp::LE: return x <= y;
                    case CompareOp::GT: return x > y;
                    case CompareOp::GE: return x >= y;
                }
                return false;
            };
            return fp ? cmp(a.f, b.f) : cmp(a.i, b.i);
        }

        // `column(i)` returns the value of column i for the current row.
        template <class Column>
        Value evaluate_scalar(const Expr& e, const Column& column) {
            switch (e.kind) {
                case ExprKind::LITERAL:
                    return e.literal;
                case ExprKind::COLUMN:
                    return column(e.column_index);
                case ExprKind::CAST: {
                    const Value v = evaluate_scalar(*e.children[0], column);
                    return v.null ? Value::null_of(e.type) : cast_value(v, e.type);
                }
                case ExprKind::ARITH: {
                    const Value a = evaluate_scalar(*e.children[0], column);
                    const Value b = evaluate_scalar(*e.children[1], column);
                    if (a.null || b.null) return Value::null_of(e.type);
                    if (e.type == LogicalType::INT64) {
                        const auto x = static_cast<std::uint64_t>(a.i);
                        const auto y = static_cast<std::uint64_t>(b.i);
                        switch (e.arith) {
                            case ArithOp::ADD: return Value::int64(wrap(x + y));
                            case ArithOp::SUB: return Value::int64(wrap(x - y));
                            case ArithOp::MUL: return Value::int64(wrap(x * y));
                            case ArithOp::DIV: break;   // division is always FLOAT64
                        }
                        return Value::int64(0);
                    }
                    switch (e.arith) {
                        case ArithOp::ADD: return Value::float64(a.f + b.f);
                        case ArithOp::SUB: return Value::float64(a.f - b.f);
                        case ArithOp::MUL: return Value::float64(a.f * b.f);
                        case ArithOp::DIV: return Value::float64(a.f / b.f);
                    }
                    return Value::float64(0.0);
                }
                case ExprKind::COMPARE: {
                    const Value a = evaluate_scalar(*e.children[0], column);
                    const Value b = evaluate_scalar(*e.children[1], column);
                    if (a.null || b.null) return Value::null_of(LogicalType::BOOL);
                    return Value::boolean(compare_values(e.cmp, a, b));
                }
                case ExprKind::AND:
                case ExprKind::OR: {
                    // The absorbing value (false for AND, true for OR) decides the
                    // result even when the other side is NULL.
                    const bool absorbing = e.kind == ExprKind::OR;
                    const Value a = evaluate_scalar(*e.children[0], column);
                    const Value b = evaluate_scalar(*e.children[1], column);
                    if (!a.null && (a.i != 0) == absorbing) return Value::boolean(absorbing);
                    if (!b.null && (b.i != 0) == absorbing) return Value::boolean(absorbing);
                    if (a.null || b.null) return Value::null_of(LogicalType::BOOL);
                    return Value::boolean(!absorbing);
                }
                case ExprKind::NOT: {
                    const Value a = evaluate_scalar(*e.children[0], column);
                    return a.null ? a : Value::boolean(a.i == 0);
                }
            }
            return Value{};
        }

    } // namespace

    Value evaluate_row(const Expr& e, const storage::ColumnarTable* table, row_id_t row) {
        return evaluate_scalar(e, [table, row](std::size_t c) {
            const auto view = table->column(c);
            return dispatch_type(view.type, [&](auto tag) {
                using T = typename decltype(tag)::type;
                return value_from<T>(view.as<T>()[row]);
            });
        });
    }

    Value evaluate_values(const Expr& e, std::span<const Value> values) {
        return evaluate_scalar(e, [values](std::size_t c) { return values[c]; });
    }

    // ------------------------------------------------------------------ Binder

    Binder::Binder(const storage::Schema& schema)
        : schema_(schema), columns_used_(schema.size(), false) {}

    ExprPtr Binder::bind(const ExprPtr& expr) {
        if (expr == nullptr) throw BindError("empty expression");
        return bind_node(*expr);
    }

    ExprPtr Binder::finish(Expr e) {
        e.bound = true;
        bool all_literal = !e.children.empty();
        for (const auto& c : e.children) all_literal = all_literal && c->kind == ExprKind::LITERAL;
        if (all_literal) {
            if (e.kind == ExprKind::ARITH && e.arith == ArithOp::DIV &&
                e.children[1]->literal.as_double() == 0.0) {
                throw BindError("division by zero in " + e.to_string());
            }
            Expr folded;
            folded.kind = ExprKind::LITERAL;
            folded.literal = evaluate_row(e, nullptr, 0);
            folded.type = folded.literal.type;
            folded.bound = true;
            return std::make_shared<const Expr>(std::move(folded));
        }
        e.slot = next_slot_++;
        return std::make_shared<const Expr>(std::move(e));
    }

    ExprPtr Binder::cast_to(ExprPtr child, LogicalType target) {
        if (child->type == target) return child;
        Expr e;
        e.kind = ExprKind::CAST;
        e.type = target;
        e.children = {std::move(child)};
        return finish(std::move(e));
    }

    ExprPtr Binder::bind_node(const Expr& in) {
        switch (in.kind) {
            case ExprKind::COLUMN: {
                const auto idx = schema_.find(in.column_name);
                if (!idx) {
                    throw BindError("unknown column '" + in.column_name + "' (columns: " + schema_.names() + ")");
                }
                Expr e;
                e.kind = ExprKind::COLUMN;
                e.column_name = schema_[*idx].name;
                e.column_index = *idx;
                e.type = schema_[*idx].type;
                e.bound = true;
                columns_used_[*idx] = true;
                return std::make_shared<const Expr>(std::move(e));
            }
            case ExprKind::LITERAL: {
                Expr e = in;
                e.type = in.literal.type;
                e.bound = true;
                return std::make_shared<const Expr>(std::move(e));
            }
            case ExprKind::CAST:
                return cast_to(bind(in.children[0]), in.type);

            case ExprKind::ARITH: {
                auto a = bind(in.children[0]);
                auto b = bind(in.children[1]);
                if (!is_numeric(a->type) || !is_numeric(b->type)) {
                    throw BindError("arithmetic needs numeric operands: " + in.to_string());
                }
                LogicalType t = LogicalType::FLOAT64;
                if (in.arith != ArithOp::DIV && is_integer(a->type) && is_integer(b->type)) {
                    t = LogicalType::INT64;
                }
                if (in.arith == ArithOp::DIV && b->kind == ExprKind::LITERAL && b->literal.as_double() == 0.0) {
                    throw BindError("division by zero in " + in.to_string());
                }
                Expr e;
                e.kind = ExprKind::ARITH;
                e.arith = in.arith;
                e.type = t;
                e.children = {cast_to(std::move(a), t), cast_to(std::move(b), t)};
                return finish(std::move(e));
            }
            case ExprKind::COMPARE: {
                auto a = bind(in.children[0]);
                auto b = bind(in.children[1]);
                const bool both_bool = a->type == LogicalType::BOOL && b->type == LogicalType::BOOL;
                if (!both_bool && (!is_numeric(a->type) || !is_numeric(b->type))) {
                    throw BindError("cannot compare " + std::string(type_name(a->type)) + " with " +
                                    std::string(type_name(b->type)) + ": " + in.to_string());
                }
                LogicalType t;
                if (a->type == b->type) {
                    t = a->type;
                } else if (b->kind == ExprKind::LITERAL && converts_exactly(b->literal, a->type)) {
                    t = a->type;
                } else if (a->kind == ExprKind::LITERAL && converts_exactly(a->literal, b->type)) {
                    t = b->type;
                } else if (is_integer(a->type) && is_integer(b->type)) {
                    t = LogicalType::INT64;
                } else {
                    t = LogicalType::FLOAT64;
                }
                Expr e;
                e.kind = ExprKind::COMPARE;
                e.cmp = in.cmp;
                e.type = LogicalType::BOOL;
                e.children = {cast_to(std::move(a), t), cast_to(std::move(b), t)};
                return finish(std::move(e));
            }
            case ExprKind::AND:
            case ExprKind::OR:
            case ExprKind::NOT: {
                Expr e;
                e.kind = in.kind;
                e.type = LogicalType::BOOL;
                for (const auto& c : in.children) {
                    auto bc = bind(c);
                    if (bc->type != LogicalType::BOOL) {
                        throw BindError("boolean operator needs BOOL operands, got " +
                                        std::string(type_name(bc->type)) + ": " + in.to_string());
                    }
                    e.children.push_back(std::move(bc));
                }
                return finish(std::move(e));
            }
        }
        throw BindError("unsupported expression");
    }

} // namespace pqe::query
