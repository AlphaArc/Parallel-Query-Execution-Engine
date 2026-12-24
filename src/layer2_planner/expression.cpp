#include "pqe/layer2_planner/expression.hpp"

#include <sstream>

namespace pqe::query {

    std::string Value::to_string() const {
        if (null) return "NULL";
        std::ostringstream os;
        switch (type) {
            case LogicalType::BOOL:    os << (i ? "true" : "false"); break;
            case LogicalType::INT32:
            case LogicalType::INT64:   os << i; break;
            case LogicalType::FLOAT32:
            case LogicalType::FLOAT64: os << f; break;
        }
        return os.str();
    }

    bool same_expr(const Expr& a, const Expr& b) noexcept {
        if (a.kind != b.kind || a.children.size() != b.children.size()) return false;
        switch (a.kind) {
            case ExprKind::COLUMN: {
                if (a.column_name.size() != b.column_name.size()) return false;
                for (std::size_t i = 0; i < a.column_name.size(); ++i) {
                    char x = a.column_name[i], y = b.column_name[i];
                    if (x >= 'A' && x <= 'Z') x = static_cast<char>(x - 'A' + 'a');
                    if (y >= 'A' && y <= 'Z') y = static_cast<char>(y - 'A' + 'a');
                    if (x != y) return false;
                }
                break;
            }
            case ExprKind::LITERAL: if (!(a.literal == b.literal)) return false; break;
            case ExprKind::COMPARE: if (a.cmp != b.cmp) return false; break;
            case ExprKind::ARITH:   if (a.arith != b.arith) return false; break;
            case ExprKind::CAST:    if (a.type != b.type) return false; break;
            case ExprKind::AND:
            case ExprKind::OR:
            case ExprKind::NOT: break;
        }
        for (std::size_t i = 0; i < a.children.size(); ++i) {
            if (!same_expr(*a.children[i], *b.children[i])) return false;
        }
        return true;
    }

    const char* op_symbol(CompareOp op) noexcept {
        switch (op) {
            case CompareOp::EQ: return "=";
            case CompareOp::NE: return "<>";
            case CompareOp::LT: return "<";
            case CompareOp::LE: return "<=";
            case CompareOp::GT: return ">";
            case CompareOp::GE: return ">=";
        }
        return "?";
    }

    const char* op_symbol(ArithOp op) noexcept {
        switch (op) {
            case ArithOp::ADD: return "+";
            case ArithOp::SUB: return "-";
            case ArithOp::MUL: return "*";
            case ArithOp::DIV: return "/";
        }
        return "?";
    }

    std::string Expr::to_string() const {
        switch (kind) {
            case ExprKind::COLUMN:  return column_name;
            case ExprKind::LITERAL: return literal.to_string();
            case ExprKind::COMPARE:
                return "(" + children[0]->to_string() + " " + op_symbol(cmp) + " " + children[1]->to_string() + ")";
            case ExprKind::ARITH:
                return "(" + children[0]->to_string() + " " + op_symbol(arith) + " " + children[1]->to_string() + ")";
            case ExprKind::AND:
                return "(" + children[0]->to_string() + " AND " + children[1]->to_string() + ")";
            case ExprKind::OR:
                return "(" + children[0]->to_string() + " OR " + children[1]->to_string() + ")";
            case ExprKind::NOT:
                return "(NOT " + children[0]->to_string() + ")";
            case ExprKind::CAST:
                return "CAST(" + children[0]->to_string() + " AS " + std::string(type_name(type)) + ")";
        }
        return "?";
    }

    namespace {
        ExprPtr make(Expr e) { return std::make_shared<const Expr>(std::move(e)); }

        ExprPtr node(ExprKind kind, std::vector<ExprPtr> children) {
            Expr e;
            e.kind = kind;
            e.children = std::move(children);
            return make(std::move(e));
        }
    }

    E::E(int v) : ptr_(lit(Value::int32(v)).ptr()) {}
    E::E(std::int64_t v) : ptr_(lit(Value::int64(v)).ptr()) {}
    E::E(double v) : ptr_(lit(Value::float64(v)).ptr()) {}
    E::E(float v) : ptr_(lit(Value::float32(v)).ptr()) {}
    E::E(bool v) : ptr_(lit(Value::boolean(v)).ptr()) {}

    E col(std::string name) {
        Expr e;
        e.kind = ExprKind::COLUMN;
        e.column_name = std::move(name);
        return E(make(std::move(e)));
    }

    E lit(Value v) {
        Expr e;
        e.kind = ExprKind::LITERAL;
        e.literal = v;
        e.type = v.type;
        return E(make(std::move(e)));
    }

    E cast(E a, LogicalType target) {
        Expr e;
        e.kind = ExprKind::CAST;
        e.type = target;
        e.children = {a.ptr()};
        return E(make(std::move(e)));
    }

    E compare(CompareOp op, E a, E b) {
        Expr e;
        e.kind = ExprKind::COMPARE;
        e.cmp = op;
        e.children = {a.ptr(), b.ptr()};
        return E(make(std::move(e)));
    }

    E arith(ArithOp op, E a, E b) {
        Expr e;
        e.kind = ExprKind::ARITH;
        e.arith = op;
        e.children = {a.ptr(), b.ptr()};
        return E(make(std::move(e)));
    }

    E operator==(E a, E b) { return compare(CompareOp::EQ, std::move(a), std::move(b)); }
    E operator!=(E a, E b) { return compare(CompareOp::NE, std::move(a), std::move(b)); }
    E operator<(E a, E b)  { return compare(CompareOp::LT, std::move(a), std::move(b)); }
    E operator<=(E a, E b) { return compare(CompareOp::LE, std::move(a), std::move(b)); }
    E operator>(E a, E b)  { return compare(CompareOp::GT, std::move(a), std::move(b)); }
    E operator>=(E a, E b) { return compare(CompareOp::GE, std::move(a), std::move(b)); }
    E operator&&(E a, E b) { return E(node(ExprKind::AND, {a.ptr(), b.ptr()})); }
    E operator||(E a, E b) { return E(node(ExprKind::OR, {a.ptr(), b.ptr()})); }
    E operator!(E a)       { return E(node(ExprKind::NOT, {a.ptr()})); }
    E operator+(E a, E b)  { return arith(ArithOp::ADD, std::move(a), std::move(b)); }
    E operator-(E a, E b)  { return arith(ArithOp::SUB, std::move(a), std::move(b)); }
    E operator*(E a, E b)  { return arith(ArithOp::MUL, std::move(a), std::move(b)); }
    E operator/(E a, E b)  { return arith(ArithOp::DIV, std::move(a), std::move(b)); }

} // namespace pqe::query
