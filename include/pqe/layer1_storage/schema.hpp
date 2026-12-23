#pragma once

// Table schema and untyped column access, so the query layer can address
// columns by name instead of through one accessor per column.

#include "pqe/common/logical_type.hpp"

#include <cassert>
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace pqe::storage {

    struct ColumnInfo {
        std::string name;
        LogicalType type;
    };

    class Schema {
    public:
        Schema() = default;
        explicit Schema(std::vector<ColumnInfo> columns) : columns_(std::move(columns)) {}

        [[nodiscard]] std::size_t size() const noexcept { return columns_.size(); }
        [[nodiscard]] const ColumnInfo& operator[](std::size_t i) const noexcept { return columns_[i]; }
        [[nodiscard]] const std::vector<ColumnInfo>& columns() const noexcept { return columns_; }

        // Case-insensitive (ASCII) lookup, as in SQL identifiers.
        [[nodiscard]] std::optional<std::size_t> find(std::string_view name) const noexcept {
            for (std::size_t i = 0; i < columns_.size(); ++i) {
                if (iequals(columns_[i].name, name)) return i;
            }
            return std::nullopt;
        }

        // "A, B, C": used in error messages.
        [[nodiscard]] std::string names() const {
            std::string out;
            for (std::size_t i = 0; i < columns_.size(); ++i) {
                if (i) out += ", ";
                out += columns_[i].name;
            }
            return out;
        }

    private:
        static bool iequals(std::string_view a, std::string_view b) noexcept {
            if (a.size() != b.size()) return false;
            for (std::size_t i = 0; i < a.size(); ++i) {
                char x = a[i], y = b[i];
                if (x >= 'A' && x <= 'Z') x = static_cast<char>(x - 'A' + 'a');
                if (y >= 'A' && y <= 'Z') y = static_cast<char>(y - 'A' + 'a');
                if (x != y) return false;
            }
            return true;
        }

        std::vector<ColumnInfo> columns_;
    };

    // Read-only, untyped view of one contiguous column.
    struct ColumnView {
        LogicalType type{LogicalType::INT32};
        const std::byte* data{nullptr};
        std::size_t size{0};

        template <class T>
        [[nodiscard]] std::span<const T> as() const noexcept {
            assert(logical_type_of_v<T> == type);
            return {reinterpret_cast<const T*>(data), size};
        }
    };

} // namespace pqe::storage
