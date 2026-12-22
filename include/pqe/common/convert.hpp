#pragma once

// Value conversion shared by the vectorized CAST kernel and the scalar
// reference evaluator, so both produce bit-identical results.

#include <cstdint>
#include <limits>
#include <type_traits>

namespace pqe {

    template <class From, class To>
    [[nodiscard]] constexpr To convert(From v) noexcept {
        if constexpr (std::is_same_v<To, std::uint8_t>) {
            // BOOL target: any non-zero value is true.
            return static_cast<std::uint8_t>(v != From{0} ? 1 : 0);
        } else if constexpr (std::is_floating_point_v<From> && std::is_integral_v<To>) {
            // Saturating float -> int (a plain static_cast is undefined for
            // NaN and out-of-range values).
            if (!(v == v)) return To{0};
            if (v >= static_cast<From>(std::numeric_limits<To>::max())) return std::numeric_limits<To>::max();
            if (v <= static_cast<From>(std::numeric_limits<To>::min())) return std::numeric_limits<To>::min();
            return static_cast<To>(v);
        } else {
            return static_cast<To>(v);
        }
    }

} // namespace pqe
