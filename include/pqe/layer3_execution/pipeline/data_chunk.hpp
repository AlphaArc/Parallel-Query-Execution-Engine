#pragma once

// Vectors and data chunks: the unit of work inside a morsel.
//
// A morsel (default 100,000 rows) is too large to keep intermediate results
// in cache, so the pipeline executor processes it in vectors of N rows
// (default 2048; 2048 x 4 B = 8 KiB per column, which fits in L1D alongside
// a few other columns). Scanned columns are zero-copy pointers into the table.

#include "pqe/common/logical_type.hpp"
#include "pqe/common/types.hpp"
#include "pqe/layer1_storage/columnar_table.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace pqe::execution::pipeline {

    inline constexpr std::size_t DEFAULT_VECTOR_SIZE = 2048;
    // Selection vectors use 16-bit indices relative to the vector start.
    inline constexpr std::size_t MAX_VECTOR_SIZE = 65536;

    using sel_t = std::uint16_t;

    // One column of a chunk. `data[i]` is the value at physical position i of
    // the chunk (0 <= i < count), whether or not position i is selected.
    struct Vector {
        LogicalType type{LogicalType::INT32};
        const std::byte* data{nullptr};

        template <class T>
        [[nodiscard]] const T* as() const noexcept { return reinterpret_cast<const T*>(data); }
        [[nodiscard]] bool valid() const noexcept { return data != nullptr; }
    };

    struct DataChunk {
        std::size_t count{0};          // physical rows, <= vector size
        row_id_t base_row{0};          // table row of physical position 0
        std::vector<Vector> columns;   // indexed by table column; unscanned = invalid

        // Active rows. sel == nullptr means all `count` rows are active.
        const sel_t* sel{nullptr};
        std::size_t sel_count{0};

        [[nodiscard]] std::size_t active_count() const noexcept { return sel ? sel_count : count; }

        void select_all() noexcept { sel = nullptr; sel_count = 0; }

        void set_selection(const sel_t* s, std::size_t n) noexcept { sel = s; sel_count = n; }
    };

    // Points `out` at rows [start, start + count) of `table`, for the columns
    // flagged in `needed` (indexed like the table schema). No data is copied.
    inline void load_chunk(const storage::ColumnarTable& table, const std::vector<bool>& needed,
                           row_id_t start, std::size_t count, DataChunk& out) {
        const auto& schema = table.schema();
        out.columns.resize(schema.size());
        for (std::size_t c = 0; c < schema.size(); ++c) {
            if (c < needed.size() && needed[c]) {
                const auto view = table.column(c);
                out.columns[c] = Vector{view.type, view.data + static_cast<std::size_t>(start) * type_size(view.type)};
            } else {
                out.columns[c] = Vector{};
            }
        }
        out.count = count;
        out.base_row = start;
        out.select_all();
    }

} // namespace pqe::execution::pipeline
