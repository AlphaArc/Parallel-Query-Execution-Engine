#include "pqe/layer3_execution/pipeline/expression_executor.hpp"

#include "pqe/common/convert.hpp"
#include "pqe/layer2_planner/binder.hpp"

#include <stdexcept>

namespace pqe::execution::pipeline {

    using query::ArithOp;
    using query::CompareOp;
    using query::Expr;
    using query::ExprKind;
    using query::value_get;

    void ExprScratch::prepare(int num_slots, std::size_t vector_size) {
        const auto slots = static_cast<std::size_t>(num_slots < 0 ? 0 : num_slots);
        values_.resize(slots);
        sels_.resize(slots);
        for (auto& v : values_) v.resize(vector_size);
        for (auto& s : sels_) s.resize(vector_size);
    }

    namespace {

        // Runs f(i) for every active position. Two loops so the dense case
        // (no selection vector) is a plain counted loop the compiler can vectorize.
        template <class F>
        inline void for_each_active(SelView s, F&& f) {
            if (!s.sel) {
                for (std::size_t i = 0; i < s.n; ++i) f(i);
            } else {
                const sel_t* p = s.sel;
                for (std::size_t k = 0; k < s.n; ++k) f(static_cast<std::size_t>(p[k]));
            }
        }

        // ----------------------------------------------------------- operators
        struct OpEq { template <class T> bool operator()(T a, T b) const noexcept { return a == b; } };
        struct OpNe { template <class T> bool operator()(T a, T b) const noexcept { return a != b; } };
        struct OpLt { template <class T> bool operator()(T a, T b) const noexcept { return a < b; } };
        struct OpLe { template <class T> bool operator()(T a, T b) const noexcept { return a <= b; } };
        struct OpGt { template <class T> bool operator()(T a, T b) const noexcept { return a > b; } };
        struct OpGe { template <class T> bool operator()(T a, T b) const noexcept { return a >= b; } };

        inline std::int64_t wrap_add(std::int64_t a, std::int64_t b) noexcept {
            return static_cast<std::int64_t>(static_cast<std::uint64_t>(a) + static_cast<std::uint64_t>(b));
        }
        inline std::int64_t wrap_sub(std::int64_t a, std::int64_t b) noexcept {
            return static_cast<std::int64_t>(static_cast<std::uint64_t>(a) - static_cast<std::uint64_t>(b));
        }
        inline std::int64_t wrap_mul(std::int64_t a, std::int64_t b) noexcept {
            return static_cast<std::int64_t>(static_cast<std::uint64_t>(a) * static_cast<std::uint64_t>(b));
        }

        // Integer arithmetic wraps (two's complement) instead of being UB,
        // matching the scalar reference evaluator.
        struct OpAdd {
            std::int64_t operator()(std::int64_t a, std::int64_t b) const noexcept { return wrap_add(a, b); }
            double operator()(double a, double b) const noexcept { return a + b; }
        };
        struct OpSub {
            std::int64_t operator()(std::int64_t a, std::int64_t b) const noexcept { return wrap_sub(a, b); }
            double operator()(double a, double b) const noexcept { return a - b; }
        };
        struct OpMul {
            std::int64_t operator()(std::int64_t a, std::int64_t b) const noexcept { return wrap_mul(a, b); }
            double operator()(double a, double b) const noexcept { return a * b; }
        };
        struct OpDiv {   // the binder makes every division FLOAT64
            std::int64_t operator()(std::int64_t, std::int64_t) const noexcept { return 0; }
            double operator()(double a, double b) const noexcept { return a / b; }
        };

        template <class F>
        decltype(auto) dispatch_cmp(CompareOp op, F&& f) {
            switch (op) {
                case CompareOp::EQ: return f(OpEq{});
                case CompareOp::NE: return f(OpNe{});
                case CompareOp::LT: return f(OpLt{});
                case CompareOp::LE: return f(OpLe{});
                case CompareOp::GT: return f(OpGt{});
                case CompareOp::GE: break;
            }
            return f(OpGe{});
        }

        template <class F>
        decltype(auto) dispatch_arith(ArithOp op, F&& f) {
            switch (op) {
                case ArithOp::ADD: return f(OpAdd{});
                case ArithOp::SUB: return f(OpSub{});
                case ArithOp::MUL: return f(OpMul{});
                case ArithOp::DIV: break;
            }
            return f(OpDiv{});
        }

        // Calls body(load_a, load_b) with loaders specialised for constant or
        // vector operands, so the per-row loop has no branch on constness.
        template <class T, class Body>
        void with_operands(const EvalVec& a, const EvalVec& b, Body&& body) {
            const T* pa = a.as<T>();
            const T* pb = b.as<T>();
            const T ca = a.is_const ? value_get<T>(a.constant) : T{};
            const T cb = b.is_const ? value_get<T>(b.constant) : T{};
            if (a.is_const) {
                body([ca](std::size_t) { return ca; }, [pb](std::size_t i) { return pb[i]; });
            } else if (b.is_const) {
                body([pa](std::size_t i) { return pa[i]; }, [cb](std::size_t) { return cb; });
            } else {
                body([pa](std::size_t i) { return pa[i]; }, [pb](std::size_t i) { return pb[i]; });
            }
        }

        // ------------------------------------------------------------- kernels

        // Branch-free selection: always write the index, advance only on match.
        template <class T, class Op>
        SelView compare_kernel(const EvalVec& a, const EvalVec& b, SelView in, sel_t* out, Op op) {
            if (a.is_const && b.is_const) {
                return op(value_get<T>(a.constant), value_get<T>(b.constant)) ? in : SelView{out, 0};
            }
            std::size_t n = 0;
            with_operands<T>(a, b, [&](auto load_a, auto load_b) {
                for_each_active(in, [&](std::size_t i) {
                    out[n] = static_cast<sel_t>(i);
                    n += op(load_a(i), load_b(i)) ? 1u : 0u;
                });
            });
            return SelView{out, n};
        }

        template <class T, class Op>
        void arith_kernel(const EvalVec& a, const EvalVec& b, SelView active, T* out, Op op) {
            with_operands<T>(a, b, [&](auto load_a, auto load_b) {
                for_each_active(active, [&](std::size_t i) { out[i] = op(load_a(i), load_b(i)); });
            });
        }

        template <class From, class To>
        void cast_kernel(const From* in, SelView active, To* out) {
            for_each_active(active, [&](std::size_t i) { out[i] = convert<From, To>(in[i]); });
        }

        SelView empty_sel(sel_t* buffer) noexcept { return SelView{buffer, 0}; }

    } // namespace

    EvalVec evaluate(const Expr& e, const DataChunk& chunk, SelView active, ExprScratch& scratch) {
        switch (e.kind) {
            case ExprKind::LITERAL:
                return EvalVec{e.type, nullptr, true, e.literal};

            case ExprKind::COLUMN: {
                const Vector& v = chunk.columns[e.column_index];
                return EvalVec{v.type, v.data, false, {}};
            }

            case ExprKind::CAST: {
                const EvalVec c = evaluate(*e.children[0], chunk, active, scratch);
                if (c.is_const) return EvalVec{e.type, nullptr, true, query::cast_value(c.constant, e.type)};
                std::byte* out = scratch.values(e.slot);
                dispatch_type(c.type, [&](auto from_tag) {
                    using From = typename decltype(from_tag)::type;
                    dispatch_type(e.type, [&](auto to_tag) {
                        using To = typename decltype(to_tag)::type;
                        cast_kernel<From, To>(c.as<From>(), active, reinterpret_cast<To*>(out));
                    });
                });
                return EvalVec{e.type, out, false, {}};
            }

            case ExprKind::ARITH: {
                const EvalVec a = evaluate(*e.children[0], chunk, active, scratch);
                const EvalVec b = evaluate(*e.children[1], chunk, active, scratch);
                std::byte* out = scratch.values(e.slot);
                dispatch_arith(e.arith, [&](auto op) {
                    if (e.type == LogicalType::INT64) {
                        arith_kernel<std::int64_t>(a, b, active, reinterpret_cast<std::int64_t*>(out), op);
                    } else {
                        arith_kernel<double>(a, b, active, reinterpret_cast<double*>(out), op);
                    }
                });
                return EvalVec{e.type, out, false, {}};
            }

            case ExprKind::COMPARE:
            case ExprKind::AND:
            case ExprKind::OR:
            case ExprKind::NOT: {
                // Boolean value wanted (not a filter): select, then scatter 0/1.
                const SelView s = select_rows(e, chunk, active, scratch);
                auto* out = reinterpret_cast<std::uint8_t*>(scratch.values(e.slot));
                for_each_active(active, [&](std::size_t i) { out[i] = 0; });
                for (std::size_t k = 0; k < s.n; ++k) out[s[k]] = 1;
                return EvalVec{LogicalType::BOOL, reinterpret_cast<const std::byte*>(out), false, {}};
            }
        }
        throw std::logic_error("evaluate: unsupported expression");
    }

    SelView select_rows(const Expr& e, const DataChunk& chunk, SelView in, ExprScratch& scratch) {
        if (in.n == 0) return in;
        switch (e.kind) {
            case ExprKind::LITERAL:
                return e.literal.i != 0 ? in : SelView{in.sel, 0};

            case ExprKind::COMPARE: {
                const EvalVec a = evaluate(*e.children[0], chunk, in, scratch);
                const EvalVec b = evaluate(*e.children[1], chunk, in, scratch);
                sel_t* out = scratch.sel(e.slot);
                return dispatch_type(a.type, [&](auto tag) {
                    using T = typename decltype(tag)::type;
                    return dispatch_cmp(e.cmp, [&](auto op) { return compare_kernel<T>(a, b, in, out, op); });
                });
            }

            case ExprKind::AND: {
                // Each conjunct only looks at rows that survived the previous one.
                const SelView left = select_rows(*e.children[0], chunk, in, scratch);
                return select_rows(*e.children[1], chunk, left, scratch);
            }

            case ExprKind::OR: {
                const SelView l = select_rows(*e.children[0], chunk, in, scratch);
                if (l.n == in.n) return in;
                const SelView r = select_rows(*e.children[1], chunk, in, scratch);
                sel_t* out = scratch.sel(e.slot);
                std::size_t i = 0, j = 0, n = 0;
                while (i < l.n && j < r.n) {
                    const std::size_t x = l[i], y = r[j];
                    if (x < y) { out[n++] = static_cast<sel_t>(x); ++i; }
                    else if (y < x) { out[n++] = static_cast<sel_t>(y); ++j; }
                    else { out[n++] = static_cast<sel_t>(x); ++i; ++j; }
                }
                for (; i < l.n; ++i) out[n++] = static_cast<sel_t>(l[i]);
                for (; j < r.n; ++j) out[n++] = static_cast<sel_t>(r[j]);
                return SelView{out, n};
            }

            case ExprKind::NOT: {
                const SelView s = select_rows(*e.children[0], chunk, in, scratch);
                sel_t* out = scratch.sel(e.slot);
                std::size_t j = 0, n = 0;
                for (std::size_t k = 0; k < in.n; ++k) {
                    const std::size_t x = in[k];
                    if (j < s.n && s[j] == x) { ++j; continue; }
                    out[n++] = static_cast<sel_t>(x);
                }
                return SelView{out, n};
            }

            case ExprKind::CAST:
            case ExprKind::ARITH:
            case ExprKind::COLUMN: {
                // Generic BOOL value (e.g. CAST(x AS BOOL)): evaluate, keep non-zero.
                if (e.slot < 0) throw std::logic_error("select_rows: BOOL expression without a slot");
                const EvalVec v = evaluate(e, chunk, in, scratch);
                if (v.is_const) return v.constant.i != 0 ? in : empty_sel(scratch.sel(e.slot));
                const auto* p = v.as<std::uint8_t>();
                sel_t* out = scratch.sel(e.slot);
                std::size_t n = 0;
                for_each_active(in, [&](std::size_t i) {
                    out[n] = static_cast<sel_t>(i);
                    n += p[i] != 0 ? 1u : 0u;
                });
                return SelView{out, n};
            }
        }
        throw std::logic_error("select_rows: unsupported expression");
    }

} // namespace pqe::execution::pipeline
