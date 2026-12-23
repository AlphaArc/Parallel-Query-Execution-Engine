#ifndef PQE_TELEMETRY_CYCLE_COUNTER_HPP
#define PQE_TELEMETRY_CYCLE_COUNTER_HPP

#include <cstdint>

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
    #define PQE_CYCLES_X86 1
    #if defined(_MSC_VER)
        #include <intrin.h>
    #else
        #include <x86intrin.h>
    #endif
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
    #define PQE_CYCLES_ARM64 1
#else
    #include <chrono>
#endif

namespace {
    // x86: time-stamp counter. AArch64: generic timer virtual count
    // (cntvct_el0, fixed frequency, not core cycles). Elsewhere: steady_clock
    // nanoseconds.
    inline std::uint64_t pqe_read_cycle_counter() noexcept {
#if defined(PQE_CYCLES_X86)
        return __rdtsc();
#elif defined(PQE_CYCLES_ARM64)
        std::uint64_t v;
        asm volatile("mrs %0, cntvct_el0" : "=r"(v));
        return v;
#else
        return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
#endif
    }
}

namespace pqe::telemetry {

    /**
     * @brief Hardware tick counter: rdtsc on x86, cntvct_el0 on AArch64,
     *        steady_clock nanoseconds elsewhere. On x86 the TSC ticks at a
     *        constant reference rate, not the current core clock.
     */
    class CycleCounter {
    public:
        CycleCounter() noexcept : start_cycles_(0), end_cycles_(0) {}

        inline void start() noexcept {
            start_cycles_ = pqe_read_cycle_counter();
        }

        inline void stop() noexcept {
            end_cycles_ = pqe_read_cycle_counter();
        }

        [[nodiscard]] inline std::uint64_t elapsed_cycles() const noexcept {
            return end_cycles_ > start_cycles_ ? (end_cycles_ - start_cycles_) : 0;
        }

    private:
        std::uint64_t start_cycles_;
        std::uint64_t end_cycles_;
    };

} // namespace pqe::telemetry

#endif // PQE_TELEMETRY_CYCLE_COUNTER_HPP
