#include "pqe/layer2_planner/planner.hpp"

#include <string>

namespace pqe::query {

    namespace {

        bool iequals(const std::string& a, const std::string& b) {
            if (a.size() != b.size()) return false;
            for (std::size_t i = 0; i < a.size(); ++i) {
                char x = a[i], y = b[i];
                if (x >= 'A' && x <= 'Z') x = static_cast<char>(x - 'A' + 'a');
                if (y >= 'A' && y <= 'Z') y = static_cast<char>(y - 'A' + 'a');
                if (x != y) return false;
            }
            return true;
        }

        std::string key_name(const ExprPtr& unbound, const ExprPtr& bound) {
            // A plain column keeps its schema name; anything else uses its text.
            if (bound->kind == ExprKind::COLUMN) return bound->column_name;
            if (bound->kind == ExprKind::CAST && bound->children[0]->kind == ExprKind::COLUMN) {
                return bound->children[0]->column_name;
            }
            return unbound->to_string();
        }

    } // namespace

    PhysicalPlan plan_query(const LogicalPlan& plan, const storage::Schema& schema, const PlannerOptions& options) {
        PhysicalPlan p;
        Binder binder(schema);

        if (plan.filter) {
            p.filter = binder.bind(plan.filter);
            if (p.filter->type != LogicalType::BOOL) {
                throw BindError("filter must be a BOOL expression, got " + std::string(type_name(p.filter->type)) +
                                ": " + plan.filter->to_string());
            }
            // A filter that folded to TRUE is no filter.
            if (p.filter->kind == ExprKind::LITERAL && p.filter->literal.i != 0) p.filter = nullptr;
        }

        if (!plan.is_aggregate()) {
            p.sink = SinkKind::ROW_IDS;
            p.output.push_back({"row_id", LogicalType::INT64});
        } else {
            if (plan.group_by.size() > MAX_GROUP_KEYS) {
                throw BindError("at most " + std::to_string(MAX_GROUP_KEYS) + " GROUP BY keys are supported");
            }
            for (const auto& key : plan.group_by) {
                const ExprPtr bound = binder.bind(key);
                if (is_floating(bound->type)) {
                    throw BindError("GROUP BY on a floating-point expression is not supported: " + key->to_string());
                }
                p.group_key_types.push_back(bound->type);
                p.group_keys.push_back(binder.bind(cast(E(key), LogicalType::INT64)));
                p.output.push_back({key_name(key, bound), bound->type});
            }

            struct Input { ExprPtr expr; LogicalType acc; };
            std::vector<Input> inputs;   // unbound, for deduplication
            for (const auto& a : plan.aggregates) {
                BoundAggregate ba;
                ba.kind = a.kind;
                ba.name = a.name;
                if (a.kind == AggKind::COUNT_STAR || a.kind == AggKind::COUNT) {
                    if (a.arg) (void)binder.bind(a.arg);   // validate the argument; no NULLs, so it is not evaluated
                    ba.output_type = LogicalType::INT64;
                } else {
                    if (!a.arg) throw BindError(std::string(agg_name(a.kind)) + " needs an argument");
                    const ExprPtr probe = binder.bind(a.arg);
                    if (!is_numeric(probe->type) && probe->type != LogicalType::BOOL) {
                        throw BindError(std::string(agg_name(a.kind)) + " needs a numeric argument: " + a.name);
                    }
                    const LogicalType acc = is_floating(probe->type) ? LogicalType::FLOAT64 : LogicalType::INT64;
                    int idx = -1;
                    for (std::size_t i = 0; i < inputs.size(); ++i) {
                        if (inputs[i].acc == acc && same_expr(*inputs[i].expr, *a.arg)) idx = static_cast<int>(i);
                    }
                    if (idx < 0) {
                        idx = static_cast<int>(p.agg_inputs.size());
                        p.agg_inputs.push_back(binder.bind(cast(E(a.arg), acc)));
                        inputs.push_back({a.arg, acc});
                    }
                    ba.input = idx;
                    ba.input_type = acc;
                    ba.output_type = a.kind == AggKind::AVG ? LogicalType::FLOAT64 : acc;
                }
                p.output.push_back({ba.name, ba.output_type});
                p.aggregates.push_back(std::move(ba));
            }

            if (p.group_keys.empty()) {
                p.sink = SinkKind::UNGROUPED;
                bool only_counts = !p.aggregates.empty();
                for (const auto& a : p.aggregates) {
                    only_counts = only_counts && (a.kind == AggKind::COUNT_STAR || a.kind == AggKind::COUNT);
                }
                if (only_counts && !p.filter && options.metadata_count) p.sink = SinkKind::METADATA_COUNT;
            } else {
                p.sink = SinkKind::GROUPED;
            }
        }

        p.stage = p.output;

        // HAVING, the SELECT list and ORDER BY expressions see the aggregation
        // output, or the table when there is no aggregation. They get their own
        // binder: they run row by row after the scan, so the columns they use
        // are not scanned.
        std::vector<storage::ColumnInfo> stage_columns;
        for (std::size_t i = 0; i < p.stage.size(); ++i) stage_columns.push_back({"#" + std::to_string(i), p.stage[i].type});
        const storage::Schema stage_schema(std::move(stage_columns));
        Binder post(plan.is_aggregate() ? stage_schema : schema);

        if (plan.having) {
            if (!plan.is_aggregate()) throw BindError("HAVING needs GROUP BY or an aggregate");
            p.having = post.bind(plan.having);
            if (p.having->type != LogicalType::BOOL) {
                throw BindError("HAVING must be a BOOL expression, got " + std::string(type_name(p.having->type)));
            }
        }
        if (!plan.projections.empty()) {
            p.output.clear();
            for (const auto& item : plan.projections) {
                p.projections.push_back(post.bind(item.expr));
                p.output.push_back({item.name, p.projections.back()->type});
            }
        }

        for (const auto& k : plan.order_by) {
            if (k.expr) {
                if (plan.projections.empty()) throw BindError("ORDER BY expressions need a SELECT list");
                p.order_by.push_back({0, k.ascending, post.bind(k.expr)});
                continue;
            }
            std::optional<std::size_t> idx;
            for (std::size_t i = 0; i < p.stage.size(); ++i) {
                if (iequals(p.stage[i].name, k.column)) { idx = i; break; }
            }
            if (!idx) {
                std::string names;
                for (std::size_t i = 0; i < p.stage.size(); ++i) names += (i ? ", " : "") + p.stage[i].name;
                throw BindError("ORDER BY column '" + k.column + "' is not an output column (" + names + ")");
            }
            p.order_by.push_back({*idx, k.ascending, nullptr});
        }
        p.limit = plan.limit;

        p.num_slots = binder.num_slots();
        p.columns_used = binder.columns_used();
        return p;
    }

    std::string PhysicalPlan::explain(const storage::Schema& schema) const {
        std::string out;
        if (sink == SinkKind::METADATA_COUNT) {
            out = "MetadataCount (no scan)";
        } else {
            out = "TableScan[";
            bool first = true;
            for (std::size_t c = 0; c < columns_used.size(); ++c) {
                if (!columns_used[c]) continue;
                out += (first ? "" : ", ") + schema[c].name;
                first = false;
            }
            out += "]";
            if (filter) out += " -> Filter " + filter->to_string();
            switch (sink) {
                case SinkKind::ROW_IDS:   out += " -> RowIds"; break;
                case SinkKind::UNGROUPED: out += " -> UngroupedAggregate"; break;
                case SinkKind::GROUPED:   out += " -> HashAggregate"; break;
                case SinkKind::METADATA_COUNT: break;
            }
        }
        if (sink != SinkKind::ROW_IDS) {
            out += " [";
            for (std::size_t i = 0; i < stage.size(); ++i) out += (i ? ", " : "") + stage[i].name;
            out += "]";
        }
        // "#i" below is column i of the aggregation output.
        if (having) out += " -> Having " + having->to_string();
        if (!order_by.empty()) {
            out += " -> OrderBy[";
            for (std::size_t i = 0; i < order_by.size(); ++i) {
                out += (i ? ", " : "") + (order_by[i].expr ? order_by[i].expr->to_string() : stage[order_by[i].column].name) + (order_by[i].ascending ? "" : " DESC");
            }
            out += "]";
        }
        if (limit) out += " -> Limit " + std::to_string(*limit);
        if (!projections.empty()) {
            out += " -> Project[";
            for (std::size_t i = 0; i < projections.size(); ++i) out += (i ? ", " : "") + projections[i]->to_string();
            out += "]";
        }
        return out;
    }

} // namespace pqe::query
