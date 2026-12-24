#include "pqe/layer2_planner/sql_parser.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <system_error>
#include <utility>

namespace pqe::query {

    namespace {

        // Trees are walked recursively, so their depth is bounded: nesting by
        // MAX_NESTING, operator chains (a + b + c ...) by MAX_OPERATORS.
        constexpr int MAX_NESTING = 64;
        constexpr int MAX_OPERATORS = 256;
        constexpr std::size_t MAX_IN_LIST = 1000;

        char lower(char c) noexcept { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; }
        bool is_digit(char c) noexcept { return c >= '0' && c <= '9'; }
        bool is_ident_start(char c) noexcept { return (lower(c) >= 'a' && lower(c) <= 'z') || c == '_'; }
        bool is_space(char c) noexcept { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }

        bool iequals(std::string_view a, std::string_view b) noexcept {
            if (a.size() != b.size()) return false;
            for (std::size_t i = 0; i < a.size(); ++i) {
                if (lower(a[i]) != lower(b[i])) return false;
            }
            return true;
        }

        // ------------------------------------------------------------- lexer

        enum class Tok : std::uint8_t { END, IDENT, QUOTED, INTEGER, DECIMAL, SYMBOL };

        struct Token {
            Tok kind{Tok::END};
            std::string_view text;     // QUOTED: without the quotes
            std::size_t begin{0};
            std::size_t end{0};
        };

        std::vector<Token> tokenize(std::string_view s) {
            std::vector<Token> out;
            std::size_t i = 0;
            auto push = [&](Tok kind, std::size_t begin, std::size_t end) {
                out.push_back({kind, s.substr(begin, end - begin), begin, end});
                i = end;
            };
            while (i < s.size()) {
                const char c = s[i];
                const char next = i + 1 < s.size() ? s[i + 1] : '\0';
                if (is_space(c)) { ++i; continue; }
                if (c == '-' && next == '-') {
                    while (i < s.size() && s[i] != '\n') ++i;
                    continue;
                }
                std::size_t j = i;
                if (is_ident_start(c)) {
                    while (j < s.size() && (is_ident_start(s[j]) || is_digit(s[j]))) ++j;
                    push(Tok::IDENT, i, j);
                } else if (is_digit(c) || (c == '.' && is_digit(next))) {
                    Tok kind = Tok::INTEGER;
                    while (j < s.size() && is_digit(s[j])) ++j;
                    if (j < s.size() && s[j] == '.') {
                        kind = Tok::DECIMAL;
                        ++j;
                        while (j < s.size() && is_digit(s[j])) ++j;
                    }
                    if (j < s.size() && lower(s[j]) == 'e') {
                        std::size_t k = j + 1;
                        if (k < s.size() && (s[k] == '+' || s[k] == '-')) ++k;
                        if (k >= s.size() || !is_digit(s[k])) throw ParseError("malformed number", i);
                        while (k < s.size() && is_digit(s[k])) ++k;
                        kind = Tok::DECIMAL;
                        j = k;
                    }
                    if (j < s.size() && (is_ident_start(s[j]) || s[j] == '.')) throw ParseError("malformed number", i);
                    push(kind, i, j);
                } else if (c == '"') {
                    const std::size_t close = s.find('"', i + 1);
                    if (close == std::string_view::npos) throw ParseError("unterminated quoted name", i);
                    if (close == i + 1) throw ParseError("empty quoted name", i);
                    out.push_back({Tok::QUOTED, s.substr(i + 1, close - i - 1), i, close + 1});
                    i = close + 1;
                } else if (c == '\'') {
                    throw ParseError("string literals are not supported", i);
                } else if ((c == '<' && (next == '=' || next == '>')) || (c == '>' && next == '=') || (c == '!' && next == '=')) {
                    push(Tok::SYMBOL, i, i + 2);
                } else if (std::string_view("()+-*/,;=<>.").find(c) != std::string_view::npos) {
                    push(Tok::SYMBOL, i, i + 1);
                } else {
                    throw ParseError("unexpected character", i);
                }
            }
            out.push_back({Tok::END, {}, s.size(), s.size()});
            return out;
        }

        // ------------------------------------------------------------ parser

        // Words that cannot be an unquoted column name or alias.
        bool is_reserved(std::string_view word) noexcept {
            for (std::string_view k : {"select", "from", "where", "group", "by", "having", "order", "limit", "offset",
                                       "as", "and", "or", "not", "between", "in", "asc", "desc", "true", "false",
                                       "null", "is", "like", "case", "distinct", "join", "on", "union", "cast"}) {
                if (iequals(word, k)) return true;
            }
            return false;
        }

        // While parsing, the k-th distinct aggregate is replaced by a reference
        // to column "@k", a name the lexer cannot produce. Once the GROUP BY
        // keys are known, resolve() turns these into stage_ref positions.
        class Parser {
        public:
            Parser(std::string_view sql, const storage::Schema& schema)
                : sql_(sql), schema_(schema), tokens_(tokenize(sql)) {}

            LogicalPlan parse() {
                expect_word("select");
                if (is_word("distinct")) fail("SELECT DISTINCT is not supported");
                do { parse_select_item(); } while (accept("," ));
                expect_word("from");
                parse_table();

                LogicalPlan plan;
                if (accept_word("where")) {
                    aggregate_error_ = "aggregates are not allowed in WHERE";
                    plan.filter = parse_expr().ptr();
                    aggregate_error_ = nullptr;
                }
                if (accept_word("group")) {
                    expect_word("by");
                    aggregate_error_ = "aggregates are not allowed in GROUP BY";
                    do { plan.group_by.push_back(parse_group_key()); } while (accept(","));
                    aggregate_error_ = nullptr;
                }
                std::optional<Item> having;
                if (accept_word("having")) {
                    const std::size_t at = peek().begin;
                    having = Item{parse_expr().ptr(), {}, at};
                }
                std::vector<std::pair<Item, bool>> order;
                if (accept_word("order")) {
                    expect_word("by");
                    do {
                        Item key = parse_order_key();
                        bool ascending = true;
                        if (accept_word("desc")) ascending = false;
                        else (void)accept_word("asc");
                        order.emplace_back(std::move(key), ascending);
                    } while (accept(","));
                }
                if (accept_word("limit")) plan.limit = parse_limit();
                (void)accept(";");
                if (peek().kind != Tok::END) fail("unexpected " + describe(peek()));

                plan.aggregates = std::move(aggregates_);
                if (having && !plan.is_aggregate()) {
                    throw ParseError("HAVING needs GROUP BY or an aggregate", having->position);
                }
                for (const auto& item : items_) plan.projections.push_back({resolve(item, plan), item.name});
                if (having) plan.having = resolve(*having, plan);
                for (const auto& [key, ascending] : order) plan.order_by.push_back({{}, ascending, resolve(key, plan)});
                return plan;
            }

        private:
            struct Item {
                ExprPtr expr;
                std::string name;
                std::size_t position{0};
            };

            // ---- tokens
            [[nodiscard]] const Token& peek(std::size_t ahead = 0) const noexcept {
                return tokens_[std::min(pos_ + ahead, tokens_.size() - 1)];
            }
            const Token& next() noexcept {
                const Token& t = peek();
                if (pos_ + 1 < tokens_.size()) ++pos_;
                return t;
            }
            [[nodiscard]] bool is_symbol(std::string_view s, std::size_t ahead = 0) const noexcept {
                return peek(ahead).kind == Tok::SYMBOL && peek(ahead).text == s;
            }
            [[nodiscard]] bool is_word(std::string_view w, std::size_t ahead = 0) const noexcept {
                return peek(ahead).kind == Tok::IDENT && iequals(peek(ahead).text, w);
            }
            bool accept(std::string_view s) noexcept { if (!is_symbol(s)) return false; (void)next(); return true; }
            bool accept_word(std::string_view w) noexcept { if (!is_word(w)) return false; (void)next(); return true; }
            void expect(std::string_view s) {
                if (!accept(s)) fail("expected '" + std::string(s) + "', found " + describe(peek()));
            }
            void expect_word(std::string_view w) {
                if (accept_word(w)) return;
                std::string upper(w);
                for (char& c : upper) c = static_cast<char>(c - 'a' + 'A');
                fail("expected " + upper + ", found " + describe(peek()));
            }
            [[nodiscard]] static std::string describe(const Token& t) {
                return t.kind == Tok::END ? "end of query" : "'" + std::string(t.text) + "'";
            }
            [[noreturn]] void fail(const std::string& message) const { throw ParseError(message, peek().begin); }

            [[nodiscard]] bool is_name() const noexcept {
                return peek().kind == Tok::QUOTED || (peek().kind == Tok::IDENT && !is_reserved(peek().text));
            }
            std::string parse_name(const char* what) {
                if (!is_name()) fail(std::string("expected ") + what + ", found " + describe(peek()));
                return std::string(next().text);
            }

            // ---- clauses
            void parse_select_item() {
                if (accept("*")) {
                    for (const auto& c : schema_.columns()) items_.push_back({col(c.name).ptr(), c.name, peek().begin});
                    return;
                }
                const std::size_t begin = peek().begin;
                ExprPtr e = parse_expr().ptr();
                const std::size_t end = tokens_[pos_ - 1].end;
                std::string name;
                if (accept_word("as") || is_name()) {
                    name = parse_name("an output name");
                } else if (e->kind == ExprKind::COLUMN && e->column_name[0] != '@') {
                    name = e->column_name;
                } else {
                    for (char c : sql_.substr(begin, end - begin)) name += is_space(c) ? ' ' : c;
                }
                items_.push_back({std::move(e), std::move(name), begin});
            }

            void parse_table() {
                const std::size_t at = peek().begin;
                const std::string table = parse_name("a table name");
                if (!iequals(table, "lineitem") && !iequals(table, "sales")) {
                    throw ParseError("unknown table '" + table + "' (the loaded dataset is called lineitem or sales)", at);
                }
                if (is_symbol(",") || is_word("join")) fail("joins are not supported");
            }

            // An integer alone is an output position.
            [[nodiscard]] const Item* output_position() {
                if (peek().kind != Tok::INTEGER) return nullptr;
                const Token& after = peek(1);
                const bool alone = after.kind == Tok::END || is_symbol(",", 1) || is_symbol(";", 1) || is_word("asc", 1) ||
                                   is_word("desc", 1) || is_word("having", 1) || is_word("order", 1) || is_word("limit", 1);
                if (!alone) return nullptr;
                const std::uint64_t n = parse_unsigned("output position");
                if (n == 0 || n > items_.size()) {
                    throw ParseError("output position " + std::to_string(n) + " is not in the SELECT list", tokens_[pos_ - 1].begin);
                }
                return &items_[static_cast<std::size_t>(n - 1)];
            }

            [[nodiscard]] const Item* output_name() const {
                if (!is_name() || is_symbol("(", 1)) return nullptr;
                const Token& after = peek(1);
                if (after.kind == Tok::SYMBOL && after.text != "," && after.text != ";") return nullptr;
                for (const auto& item : items_) {
                    if (iequals(item.name, peek().text)) return &item;
                }
                return nullptr;
            }

            ExprPtr parse_group_key() {
                const std::size_t at = peek().begin;
                const Item* item = output_position();
                // A table column wins over an output name, as in PostgreSQL.
                if (!item && !schema_.find(peek().text)) {
                    item = output_name();
                    if (item) (void)next();
                }
                if (!item) return parse_expr().ptr();
                if (uses_aggregate(*item->expr)) throw ParseError(aggregate_error_, at);
                return item->expr;
            }

            Item parse_order_key() {
                const std::size_t at = peek().begin;
                const Item* item = output_position();
                if (!item) {
                    item = output_name();      // an output name wins over a column
                    if (item) (void)next();
                }
                return {item ? item->expr : parse_expr().ptr(), {}, at};
            }

            std::size_t parse_limit() {
                if (peek().kind != Tok::INTEGER) fail("LIMIT needs a non-negative integer, found " + describe(peek()));
                const std::uint64_t n = parse_unsigned("LIMIT");
                if (is_word("offset")) fail("OFFSET is not supported");
                return static_cast<std::size_t>(std::min<std::uint64_t>(n, std::numeric_limits<std::size_t>::max()));
            }

            std::uint64_t parse_unsigned(const char* what) {
                const Token& t = next();
                std::uint64_t n = 0;
                const auto [ptr, ec] = std::from_chars(t.text.data(), t.text.data() + t.text.size(), n);
                if (ec != std::errc() || ptr != t.text.data() + t.text.size()) {
                    throw ParseError(std::string(what) + " is out of range", t.begin);
                }
                return n;
            }

            // ---- expressions, lowest precedence first
            struct Nested {
                explicit Nested(Parser& p) : parser(p) {
                    if (++parser.nesting_ > MAX_NESTING) parser.fail("expression is nested too deeply");
                }
                ~Nested() { --parser.nesting_; }
                Nested(const Nested&) = delete;
                Nested& operator=(const Nested&) = delete;
                Parser& parser;
            };

            void count_operator() {
                if (++operators_ > MAX_OPERATORS) fail("query has more than " + std::to_string(MAX_OPERATORS) + " operators");
            }

            E parse_expr() {
                const Nested guard(*this);
                E e = parse_and();
                while (accept_word("or")) { count_operator(); e = std::move(e) || parse_and(); }
                return e;
            }

            E parse_and() {
                E e = parse_not();
                while (accept_word("and")) { count_operator(); e = std::move(e) && parse_not(); }
                return e;
            }

            E parse_not() {
                bool negate = false;
                while (accept_word("not")) { count_operator(); negate = !negate; }
                E e = parse_comparison();
                return negate ? !std::move(e) : e;
            }

            [[nodiscard]] std::optional<CompareOp> comparison_operator() const noexcept {
                if (is_symbol("=")) return CompareOp::EQ;
                if (is_symbol("<>") || is_symbol("!=")) return CompareOp::NE;
                if (is_symbol("<")) return CompareOp::LT;
                if (is_symbol("<=")) return CompareOp::LE;
                if (is_symbol(">")) return CompareOp::GT;
                if (is_symbol(">=")) return CompareOp::GE;
                return std::nullopt;
            }

            E parse_comparison() {
                E e = parse_sum();
                if (const auto op = comparison_operator()) {
                    (void)next();
                    count_operator();
                    e = compare(*op, std::move(e), parse_sum());
                    if (comparison_operator()) fail("comparisons cannot be chained; use AND or parentheses");
                    return e;
                }
                const bool negate = is_word("not") && (is_word("between", 1) || is_word("in", 1));
                if (negate) (void)next();
                if (accept_word("between")) {
                    count_operator();
                    E low = parse_sum();
                    expect_word("and");
                    E high = parse_sum();
                    e = e >= std::move(low) && e <= std::move(high);
                } else if (accept_word("in")) {
                    count_operator();
                    expect("(");
                    if (is_word("select")) fail("subqueries are not supported");
                    std::vector<E> any;
                    do {
                        if (any.size() == MAX_IN_LIST) fail("IN list has more than " + std::to_string(MAX_IN_LIST) + " values");
                        any.push_back(e == parse_sum());
                    } while (accept(","));
                    expect(")");
                    e = any_of(any, 0, any.size());
                } else if (is_word("is") || is_word("like")) {
                    fail(describe(peek()) + " is not supported");
                }
                return negate ? !std::move(e) : e;
            }

            // Balanced OR tree, so a long IN list stays shallow.
            static E any_of(const std::vector<E>& terms, std::size_t begin, std::size_t end) {
                if (end - begin == 1) return terms[begin];
                const std::size_t mid = begin + (end - begin) / 2;
                return any_of(terms, begin, mid) || any_of(terms, mid, end);
            }

            E parse_sum() {
                E e = parse_product();
                while (is_symbol("+") || is_symbol("-")) {
                    count_operator();
                    const ArithOp op = next().text == "+" ? ArithOp::ADD : ArithOp::SUB;
                    e = arith(op, std::move(e), parse_product());
                }
                return e;
            }

            E parse_product() {
                E e = parse_unary();
                while (is_symbol("*") || is_symbol("/")) {
                    count_operator();
                    const ArithOp op = next().text == "*" ? ArithOp::MUL : ArithOp::DIV;
                    e = arith(op, std::move(e), parse_unary());
                }
                return e;
            }

            E parse_unary() {
                bool negate = false;
                while (is_symbol("-") || is_symbol("+")) {
                    count_operator();
                    if (next().text == "-") negate = !negate;
                }
                if (peek().kind == Tok::INTEGER || peek().kind == Tok::DECIMAL) return parse_number(negate);
                E e = parse_primary();
                return negate ? E(-1) * std::move(e) : e;
            }

            E parse_number(bool negate) {
                const Token& t = next();
                const char* first = t.text.data();
                const char* last = first + t.text.size();
                if (t.kind == Tok::DECIMAL) {
                    double v = 0.0;
                    const auto [ptr, ec] = std::from_chars(first, last, v);
                    if (ec != std::errc() || ptr != last) throw ParseError("number is out of range", t.begin);
                    return E(negate ? -v : v);
                }
                std::uint64_t u = 0;
                const auto [ptr, ec] = std::from_chars(first, last, u);
                const std::uint64_t limit = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) + (negate ? 1u : 0u);
                if (ec != std::errc() || ptr != last || u > limit) throw ParseError("integer is out of range", t.begin);
                const auto v = static_cast<std::int64_t>(negate ? 0u - u : u);
                if (v >= std::numeric_limits<std::int32_t>::min() && v <= std::numeric_limits<std::int32_t>::max()) {
                    return lit(Value::int32(static_cast<std::int32_t>(v)));
                }
                return lit(Value::int64(v));
            }

            E parse_primary() {
                if (accept("(")) {
                    if (is_word("select")) fail("subqueries are not supported");
                    E e = parse_expr();
                    expect(")");
                    return e;
                }
                if (accept_word("true")) return E(true);
                if (accept_word("false")) return E(false);
                if (is_word("null")) fail("NULL literals are not supported");
                if (is_word("case")) fail("CASE is not supported");
                if (accept_word("cast")) return parse_cast();
                if (peek().kind == Tok::IDENT && is_symbol("(", 1)) return parse_aggregate();
                if (!is_name()) fail("expected an expression, found " + describe(peek()));
                std::string name = parse_name("a column");
                if (is_symbol(".")) fail("qualified column names are not supported");
                return col(std::move(name));
            }

            E parse_cast() {
                expect("(");
                E e = parse_expr();
                expect_word("as");
                LogicalType type = LogicalType::FLOAT64;
                if (is_word("float") || is_word("real")) type = LogicalType::FLOAT32;
                else if (!is_word("double")) fail("CAST supports DOUBLE, FLOAT and REAL, found " + describe(peek()));
                (void)next();
                expect(")");
                return cast(std::move(e), type);
            }

            E parse_aggregate() {
                const Token& name = peek();
                std::optional<AggKind> kind;
                if (is_word("count")) kind = AggKind::COUNT;
                else if (is_word("sum")) kind = AggKind::SUM;
                else if (is_word("min")) kind = AggKind::MIN;
                else if (is_word("max")) kind = AggKind::MAX;
                else if (is_word("avg")) kind = AggKind::AVG;
                if (!kind) fail("unknown function " + describe(name));
                if (aggregate_error_) fail(aggregate_error_);
                (void)next();
                expect("(");
                if (is_word("distinct")) fail("DISTINCT is not supported");

                AggSpec spec = count_star();
                if (*kind != AggKind::COUNT || !accept("*")) {
                    aggregate_error_ = "aggregates cannot be nested";
                    const E arg = parse_expr();
                    aggregate_error_ = nullptr;
                    switch (*kind) {
                        case AggKind::COUNT_STAR:
                        case AggKind::COUNT: spec = count(arg); break;
                        case AggKind::SUM:   spec = sum(arg); break;
                        case AggKind::MIN:   spec = min(arg); break;
                        case AggKind::MAX:   spec = max(arg); break;
                        case AggKind::AVG:   spec = avg(arg); break;
                    }
                }
                expect(")");

                std::size_t k = 0;
                while (k < aggregates_.size() && !(aggregates_[k].kind == spec.kind &&
                                                   (!spec.arg || same_expr(*aggregates_[k].arg, *spec.arg)))) ++k;
                if (k == aggregates_.size()) aggregates_.push_back(std::move(spec));
                return col("@" + std::to_string(k));
            }

            // ---- grouping
            [[nodiscard]] static bool uses_aggregate(const Expr& e) {
                if (e.kind == ExprKind::COLUMN) return e.column_name[0] == '@';
                for (const auto& c : e.children) if (uses_aggregate(*c)) return true;
                return false;
            }

            // Rewrites an expression of an aggregate query over the aggregation
            // output: GROUP BY expressions and aggregates become stage_refs.
            [[nodiscard]] static ExprPtr resolve(const Item& item, const LogicalPlan& plan) {
                return plan.is_aggregate() ? resolve(item.expr, plan, item.position) : item.expr;
            }

            [[nodiscard]] static ExprPtr resolve(const ExprPtr& e, const LogicalPlan& plan, std::size_t position) {
                for (std::size_t k = 0; k < plan.group_by.size(); ++k) {
                    if (same_expr(*e, *plan.group_by[k])) return stage_ref(k).ptr();
                }
                if (e->kind == ExprKind::COLUMN) {
                    if (e->column_name[0] == '@') {
                        return stage_ref(plan.group_by.size() + std::stoul(e->column_name.substr(1))).ptr();
                    }
                    throw ParseError("column '" + e->column_name + "' must be in GROUP BY or inside an aggregate", position);
                }
                if (e->children.empty()) return e;
                Expr copy = *e;
                for (auto& c : copy.children) c = resolve(c, plan, position);
                return std::make_shared<const Expr>(std::move(copy));
            }

            std::string_view sql_;
            const storage::Schema& schema_;
            std::vector<Token> tokens_;
            std::size_t pos_{0};
            int nesting_{0};
            int operators_{0};
            const char* aggregate_error_{nullptr};   // set where aggregates are not allowed
            std::vector<Item> items_;
            std::vector<AggSpec> aggregates_;
        };

    } // namespace

    LogicalPlan parse_sql(std::string_view sql, const storage::Schema& schema) { return Parser(sql, schema).parse(); }

    std::vector<std::string> split_statements(std::string_view script) {
        std::vector<std::string> out;
        std::size_t begin = 0;
        bool has_sql = false;
        for (std::size_t i = 0; i <= script.size(); ++i) {
            if (i == script.size() || script[i] == ';') {
                if (has_sql) out.emplace_back(script.substr(begin, i - begin));
                begin = i + 1;
                has_sql = false;
            } else if (script[i] == '-' && i + 1 < script.size() && script[i + 1] == '-') {
                while (i + 1 < script.size() && script[i + 1] != '\n') ++i;
            } else if (script[i] == '"' || script[i] == '\'') {
                has_sql = true;
                const std::size_t close = script.find(script[i], i + 1);
                i = close == std::string_view::npos ? script.size() - 1 : close;
            } else if (!is_space(script[i])) {
                has_sql = true;
            }
        }
        return out;
    }

} // namespace pqe::query
