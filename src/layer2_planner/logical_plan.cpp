#include "pqe/layer2_planner/logical_plan.hpp"

namespace pqe::query {

    const char* agg_name(AggKind kind) noexcept {
        switch (kind) {
            case AggKind::COUNT_STAR: return "COUNT";
            case AggKind::COUNT:      return "COUNT";
            case AggKind::SUM:        return "SUM";
            case AggKind::MIN:        return "MIN";
            case AggKind::MAX:        return "MAX";
            case AggKind::AVG:        return "AVG";
        }
        return "?";
    }

    namespace {
        AggSpec make_agg(AggKind kind, const E& arg) {
            std::string text = arg.to_string();
            // Drop the outer parentheses that Expr::to_string puts around binary nodes.
            if (text.size() > 1 && text.front() == '(' && text.back() == ')') text = text.substr(1, text.size() - 2);
            return AggSpec{kind, arg.ptr(), std::string(agg_name(kind)) + "(" + text + ")"};
        }
    }

    AggSpec count_star() { return AggSpec{AggKind::COUNT_STAR, nullptr, "COUNT(*)"}; }
    AggSpec count(const E& arg) { return make_agg(AggKind::COUNT, arg); }
    AggSpec sum(const E& arg) { return make_agg(AggKind::SUM, arg); }
    AggSpec min(const E& arg) { return make_agg(AggKind::MIN, arg); }
    AggSpec max(const E& arg) { return make_agg(AggKind::MAX, arg); }
    AggSpec avg(const E& arg) { return make_agg(AggKind::AVG, arg); }

    QueryBuilder& QueryBuilder::filter(const E& predicate) {
        plan_.filter = plan_.filter ? (E(plan_.filter) && predicate).ptr() : predicate.ptr();
        return *this;
    }

    QueryBuilder& QueryBuilder::group_by(const std::vector<E>& keys) {
        for (const auto& k : keys) plan_.group_by.push_back(k.ptr());
        return *this;
    }

    QueryBuilder& QueryBuilder::aggregate(const std::vector<AggSpec>& aggs) {
        plan_.aggregates.insert(plan_.aggregates.end(), aggs.begin(), aggs.end());
        return *this;
    }

    QueryBuilder& QueryBuilder::order_by(const std::vector<OrderKey>& keys) {
        plan_.order_by.insert(plan_.order_by.end(), keys.begin(), keys.end());
        return *this;
    }

    QueryBuilder& QueryBuilder::limit(std::size_t n) {
        plan_.limit = n;
        return *this;
    }

    std::string LogicalPlan::to_string() const {
        std::string out = "SELECT ";
        if (!projections.empty()) {
            for (std::size_t i = 0; i < projections.size(); ++i) out += (i ? ", " : "") + projections[i].expr->to_string();
        } else if (!is_aggregate()) {
            out += "row_id";
        } else {
            bool first = true;
            for (const auto& g : group_by) {
                out += (first ? "" : ", ") + g->to_string();
                first = false;
            }
            for (const auto& a : aggregates) {
                out += (first ? "" : ", ") + a.name;
                first = false;
            }
        }
        out += " FROM table";
        if (filter) out += " WHERE " + filter->to_string();
        if (!group_by.empty()) {
            out += " GROUP BY ";
            for (std::size_t i = 0; i < group_by.size(); ++i) out += (i ? ", " : "") + group_by[i]->to_string();
        }
        if (having) out += " HAVING " + having->to_string();
        if (!order_by.empty()) {
            out += " ORDER BY ";
            for (std::size_t i = 0; i < order_by.size(); ++i) {
                out += (i ? ", " : "") + (order_by[i].expr ? order_by[i].expr->to_string() : order_by[i].column) + (order_by[i].ascending ? "" : " DESC");
            }
        }
        if (limit) out += " LIMIT " + std::to_string(*limit);
        return out;
    }

} // namespace pqe::query
