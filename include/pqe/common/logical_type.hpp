#pragma once

// Logical column types used by the schema, the expression layer and the
// vectorized executor. The set is kept small on purpose: every operator kernel
// is a template over these types, so each extra type multiplies code size.

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <type_traits>

namespace pqe {

    enum class LogicalType : std::uint8_t {
        INT32,
        INT64,
        FLOAT32,
        FLOAT64,
        BOOL,      // stored as one byte per value (0 or 1)
    };

    [[nodiscard]] constexpr std::size_t type_size(LogicalType t) noexcept {
        switch (t) {
            case LogicalType::INT32:   return 4;
            case LogicalType::INT64:   return 8;
            case LogicalType::FLOAT32: return 4;
            case LogicalType::FLOAT64: return 8;
            case LogicalType::BOOL:    return 1;
        }
        return 0;
    }

    [[nodiscard]] constexpr std::string_view type_name(LogicalType t) noexcept {
        switch (t) {
            case LogicalType::INT32:   return "INT32";
            case LogicalType::INT64:   return "INT64";
            case LogicalType::FLOAT32: return "FLOAT32";
            case LogicalType::FLOAT64: return "FLOAT64";
            case LogicalType::BOOL:    return "BOOL";
        }
        return "?";
    }

    [[nodiscard]] constexpr bool is_integer(LogicalType t) noexcept {
        return t == LogicalType::INT32 || t == LogicalType::INT64;
    }

    [[nodiscard]] constexpr bool is_floating(LogicalType t) noexcept {
        return t == LogicalType::FLOAT32 || t == LogicalType::FLOAT64;
    }

    [[nodiscard]] constexpr bool is_numeric(LogicalType t) noexcept {
        return is_integer(t) || is_floating(t);
    }

    // C++ storage type for each logical type.
    template <LogicalType T> struct CppTypeOf;
    template <> struct CppTypeOf<LogicalType::INT32>   { using type = std::int32_t; };
    template <> struct CppTypeOf<LogicalType::INT64>   { using type = std::int64_t; };
    template <> struct CppTypeOf<LogicalType::FLOAT32> { using type = float; };
    template <> struct CppTypeOf<LogicalType::FLOAT64> { using type = double; };
    template <> struct CppTypeOf<LogicalType::BOOL>    { using type = std::uint8_t; };

    template <LogicalType T>
    using cpp_type_t = typename CppTypeOf<T>::type;

    // Logical type for a C++ storage type.
    template <class T> inline constexpr bool always_false_v = false;

    template <class T>
    constexpr LogicalType logical_type_of() noexcept {
        if constexpr (std::is_same_v<T, std::int32_t>) return LogicalType::INT32;
        else if constexpr (std::is_same_v<T, std::int64_t>) return LogicalType::INT64;
        else if constexpr (std::is_same_v<T, float>) return LogicalType::FLOAT32;
        else if constexpr (std::is_same_v<T, double>) return LogicalType::FLOAT64;
        else if constexpr (std::is_same_v<T, std::uint8_t>) return LogicalType::BOOL;
        else static_assert(always_false_v<T>, "no logical type for this C++ type");
    }

    template <class T>
    inline constexpr LogicalType logical_type_of_v = logical_type_of<T>();

    // Calls f(std::type_identity<T>{}) with T the storage type of `t`.
    // Used to turn a runtime type into a template argument once per vector.
    template <class F>
    decltype(auto) dispatch_type(LogicalType t, F&& f) {
        switch (t) {
            case LogicalType::INT32:   return f(std::type_identity<std::int32_t>{});
            case LogicalType::INT64:   return f(std::type_identity<std::int64_t>{});
            case LogicalType::FLOAT32: return f(std::type_identity<float>{});
            case LogicalType::FLOAT64: return f(std::type_identity<double>{});
            case LogicalType::BOOL:    break;
        }
        return f(std::type_identity<std::uint8_t>{});
    }

} // namespace pqe
