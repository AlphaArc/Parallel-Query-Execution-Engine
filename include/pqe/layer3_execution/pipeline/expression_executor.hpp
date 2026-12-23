#pragma once

// Vectorized interpreter for bound expressions.
//
// Dispatch on node kind, operator and type happens once per vector; the
// inner loops are templates (one instantiation per type/operator pair) so the
// compiler can unroll and vectorize them. That spreads the interpretation cost
// over N rows instead of paying it per row (the MonetDB/X100 idea).

#include "pqe/layer2_planner/expression.hpp"
#include "pqe/layer3_execution/pipeline/data_chunk.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace pqe::execution::pipeline {

    // A set of active row positions within a chunk.
    // sel == nullptr means the dense range [0, n).
    struct SelView {
        const sel_t* sel{nullptr};
        std::size_t n{0};

        [[nodiscard]] std::size_t operator[](std::size_t k) const noexcept {
            return sel ? static_cast<std::size_t>(sel[k]) : k;
        }
    };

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

    [[nodiscard]] inline SelView active_rows(const DataChunk& chunk) noexcept {
        return SelView{chunk.sel, chunk.active_count()};
    }

    // Result of evaluating an expression: a column of values indexed by
    // physical position (valid at the active positions), or a constant.
    struct EvalVec {
        LogicalType type{LogicalType::INT64};
        const std::byte* data{nullptr};
        bool is_const{false};
        query::Value constant;

        template <class T>
        [[nodiscard]] const T* as() const noexcept { return reinterpret_cast<const T*>(data); }
    };

    // Per-thread output buffers, one value buffer and one selection buffer
    // per expression slot. Allocated once per query, reused for every vector.
    class ExprScratch {
    public:
        void prepare(int num_slots, std::size_t vector_size);

        [[nodiscard]] std::byte* values(int slot) noexcept {
            return reinterpret_cast<std::byte*>(values_[static_cast<std::size_t>(slot)].data());
        }
        [[nodiscard]] sel_t* sel(int slot) noexcept { return sels_[static_cast<std::size_t>(slot)].data(); }

    private:
        std::vector<std::vector<std::uint64_t>> values_;   // 8-byte aligned
        std::vector<std::vector<sel_t>> sels_;
    };

    // Evaluates `e` at the active positions of `chunk`.
    [[nodiscard]] EvalVec evaluate(const query::Expr& e, const DataChunk& chunk, SelView active, ExprScratch& scratch);

    // Returns the subset of `in` where the BOOL expression `e` is true,
    // in ascending order.
    [[nodiscard]] SelView select_rows(const query::Expr& e, const DataChunk& chunk, SelView in, ExprScratch& scratch);

} // namespace pqe::execution::pipeline
