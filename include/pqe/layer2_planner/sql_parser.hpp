#pragma once

// SQL front end: a hand-written lexer and recursive-descent parser that turns
// one SELECT statement into a LogicalPlan.
//
//   SELECT <* | expr [[AS] name], ...>
//   FROM lineitem
//   [WHERE expr] [GROUP BY expr, ...] [HAVING expr]
//   [ORDER BY expr [ASC|DESC], ...] [LIMIT n] [;]
//
//   expr: OR, AND, NOT, = <> != < <= > >=, [NOT] BETWEEN, [NOT] IN (list),
//         + - * /, unary + -, parentheses, CAST(expr AS DOUBLE|FLOAT|REAL),
//         numbers, TRUE, FALSE, columns, "quoted" names, and the aggregates
//         COUNT(*), COUNT, SUM, MIN, MAX, AVG.
//
// GROUP BY and ORDER BY also take an output position (1 = first) or an output
// name. Keywords and names are case-insensitive; -- starts a comment.
//
// Not supported: joins, subqueries, DISTINCT, strings, NULL literals, OFFSET,
// GROUP BY on floating-point expressions.

#include "pqe/layer1_storage/schema.hpp"
#include "pqe/layer2_planner/logical_plan.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace pqe::query {

    // Syntax error, or a query that breaks the grouping rules.
    class ParseError : public std::runtime_error {
    public:
        ParseError(const std::string& message, std::size_t position)
            : std::runtime_error(message), position_(position) {}
        // Byte offset in the SQL text.
        [[nodiscard]] std::size_t position() const noexcept { return position_; }

    private:
        std::size_t position_;
    };

    // `schema` expands SELECT * and tells columns from output names. Column
    // names and types are checked later, by plan_query (BindError).
    [[nodiscard]] LogicalPlan parse_sql(std::string_view sql, const storage::Schema& schema);

    // Splits a script at semicolons, ignoring those in quotes and comments.
    // Statements without any SQL are dropped.
    [[nodiscard]] std::vector<std::string> split_statements(std::string_view script);

} // namespace pqe::query
