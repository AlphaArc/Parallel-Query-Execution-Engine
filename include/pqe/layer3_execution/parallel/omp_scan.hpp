#pragma once

#include "pqe/common/types.hpp"
#include "pqe/layer1_storage/columnar_table.hpp"

#include <cstddef>
#include <functional>

namespace pqe::execution::parallel {

    class OmpScan {
    public:
        // morsel_size: rows per work unit handed to a thread (also the chunk
        // size when iterating over a selection vector).
        explicit OmpScan(const storage::ColumnarTable& table,
                       std::size_t morsel_size = pqe::DEFAULT_MORSEL_SIZE) noexcept;

        // Functional scan: executes a callback per row in parallel across threads.
        // NOTE: callback must be thread-safe!
        void for_each(const std::function<void(row_id_t)>& callback) const;

    private:
        const storage::ColumnarTable& table_;
        std::size_t morsel_size_;
    };

} // namespace pqe::execution::parallel
