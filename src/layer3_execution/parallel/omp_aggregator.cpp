#include "pqe/layer3_execution/parallel/omp_aggregator.hpp"
#include "pqe/layer1_storage/morsel_allocator.hpp"

#include "pqe/layer4_concurrency/atomic_accumulator.hpp"

#include <omp.h>

#include <algorithm>
#include <limits>

// SIMD kernels load 8 (AVX2) or 4 (NEON) single-precision values at a time,
// but every SUM is accumulated in double precision, the same as the scalar and
// sequential paths. Accumulating in float lanes loses ~7 significant digits on
// TPC-H-sized sums. NEON double-precision vectors need AArch64.
#if defined(__AVX2__)
#define PQE_SIMD_AVX2 1
#include <immintrin.h>

namespace {
    // Adds the 8 floats of v to two 4-lane double accumulators.
    inline void add_ps_as_pd(__m256 v, __m256d& lo, __m256d& hi) noexcept {
        lo = _mm256_add_pd(lo, _mm256_cvtps_pd(_mm256_castps256_ps128(v)));
        hi = _mm256_add_pd(hi, _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1)));
    }

    inline double hsum_pd(__m256d lo, __m256d hi) noexcept {
        double buf[4];
        _mm256_storeu_pd(buf, _mm256_add_pd(lo, hi));
        return (buf[0] + buf[1]) + (buf[2] + buf[3]);
    }

    inline float hmin_ps(__m256 v) noexcept {
        float buf[8];
        _mm256_storeu_ps(buf, v);
        return *std::min_element(buf, buf + 8);
    }

    inline float hmax_ps(__m256 v) noexcept {
        float buf[8];
        _mm256_storeu_ps(buf, v);
        return *std::max_element(buf, buf + 8);
    }

    // Accumulates price * (1 - discount) * quantity for 8 rows, computed in
    // double with the same operation order as the scalar code.
    inline void add_net_sales(__m256 p, __m256 d, __m256i q, __m256d& lo, __m256d& hi) noexcept {
        const __m256d ones = _mm256_set1_pd(1.0);
        const __m256d p_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(p));
        const __m256d p_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(p, 1));
        const __m256d d_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(d));
        const __m256d d_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(d, 1));
        const __m256d q_lo = _mm256_cvtepi32_pd(_mm256_castsi256_si128(q));
        const __m256d q_hi = _mm256_cvtepi32_pd(_mm256_extracti128_si256(q, 1));
        lo = _mm256_add_pd(lo, _mm256_mul_pd(_mm256_mul_pd(p_lo, _mm256_sub_pd(ones, d_lo)), q_lo));
        hi = _mm256_add_pd(hi, _mm256_mul_pd(_mm256_mul_pd(p_hi, _mm256_sub_pd(ones, d_hi)), q_hi));
    }
}
#elif defined(__ARM_NEON) && defined(__aarch64__)
#define PQE_SIMD_NEON 1
#include <arm_neon.h>

namespace {
    inline void add_ps_as_pd(float32x4_t v, float64x2_t& lo, float64x2_t& hi) noexcept {
        lo = vaddq_f64(lo, vcvt_f64_f32(vget_low_f32(v)));
        hi = vaddq_f64(hi, vcvt_high_f64_f32(v));
    }

    inline double hsum_pd(float64x2_t lo, float64x2_t hi) noexcept {
        return vaddvq_f64(vaddq_f64(lo, hi));
    }

    inline float hmin_ps(float32x4_t v) noexcept { return vminvq_f32(v); }
    inline float hmax_ps(float32x4_t v) noexcept { return vmaxvq_f32(v); }

    inline void add_net_sales(float32x4_t p, float32x4_t d, int32x4_t q,
                              float64x2_t& lo, float64x2_t& hi) noexcept {
        const float64x2_t ones = vdupq_n_f64(1.0);
        const float64x2_t p_lo = vcvt_f64_f32(vget_low_f32(p));
        const float64x2_t p_hi = vcvt_high_f64_f32(p);
        const float64x2_t d_lo = vcvt_f64_f32(vget_low_f32(d));
        const float64x2_t d_hi = vcvt_high_f64_f32(d);
        const float64x2_t q_lo = vcvtq_f64_s64(vmovl_s32(vget_low_s32(q)));
        const float64x2_t q_hi = vcvtq_f64_s64(vmovl_high_s32(q));
        lo = vaddq_f64(lo, vmulq_f64(vmulq_f64(p_lo, vsubq_f64(ones, d_lo)), q_lo));
        hi = vaddq_f64(hi, vmulq_f64(vmulq_f64(p_hi, vsubq_f64(ones, d_hi)), q_hi));
    }
}
#endif

namespace pqe::execution::parallel {

    OmpAggregator::OmpAggregator(const storage::ColumnarTable& table, std::size_t morsel_size) noexcept
        : table_(table), morsel_size_(morsel_size == 0 ? pqe::DEFAULT_MORSEL_SIZE : morsel_size) {}

    std::size_t OmpAggregator::count() const noexcept {
        return table_.row_count();
    }

    std::size_t OmpAggregator::count(const std::vector<row_id_t>& selection) const noexcept {
        return selection.size();
    }

    double OmpAggregator::sum_price() const noexcept {
        const auto prices = table_.prices();
        storage::MorselAllocator allocator(table_.row_count(), morsel_size_);
        concurrency::AtomicAccumulator<double> global_sum(0.0);

        #pragma omp parallel
        {
            double local_sum = 0.0;
            while (auto morsel_opt = allocator.get_next_morsel()) {
                const auto& morsel = *morsel_opt;
                for (row_id_t r = morsel.start_row; r < morsel.end_row; ++r) {
                    local_sum += prices[r];
                }
            }
            global_sum.add(local_sum);
        }
        return global_sum.load();
    }

    double OmpAggregator::sum_price(const std::vector<row_id_t>& selection) const noexcept {
        const auto prices = table_.prices();
        concurrency::AtomicAccumulator<double> global_sum(0.0);

        const auto chunk = static_cast<int>(std::min<std::size_t>(morsel_size_, 1u << 30));

        #pragma omp parallel
        {
            double local_sum = 0.0;
            #pragma omp for schedule(dynamic, chunk)
            for (std::int64_t i = 0; i < static_cast<std::int64_t>(selection.size()); ++i) { // signed: MSVC OpenMP 2.0
                local_sum += prices[selection[i]];
            }
            global_sum.add(local_sum);
        }
        return global_sum.load();
    }

    std::int64_t OmpAggregator::sum_quantity() const noexcept {
        const auto qty = table_.quantities();
        storage::MorselAllocator allocator(table_.row_count(), morsel_size_);
        concurrency::AtomicAccumulator<std::int64_t> global_sum(0);

        #pragma omp parallel
        {
            std::int64_t local_sum = 0;
            while (auto morsel_opt = allocator.get_next_morsel()) {
                const auto& morsel = *morsel_opt;
                for (row_id_t r = morsel.start_row; r < morsel.end_row; ++r) {
                    local_sum += qty[r];
                }
            }
            global_sum.add(local_sum);
        }
        return global_sum.load();
    }

    std::int64_t OmpAggregator::sum_quantity(const std::vector<row_id_t>& selection) const noexcept {
        const auto qty = table_.quantities();
        concurrency::AtomicAccumulator<std::int64_t> global_sum(0);

        const auto chunk = static_cast<int>(std::min<std::size_t>(morsel_size_, 1u << 30));

        #pragma omp parallel
        {
            std::int64_t local_sum = 0;
            #pragma omp for schedule(dynamic, chunk)
            for (std::int64_t i = 0; i < static_cast<std::int64_t>(selection.size()); ++i) { // signed: MSVC OpenMP 2.0
                local_sum += qty[selection[i]];
            }
            global_sum.add(local_sum);
        }
        return global_sum.load();
    }

    
    std::int64_t OmpAggregator::sum_quantity_where_category(std::int32_t target_category) const noexcept {
        const auto cats = table_.category_ids();
        const auto qty = table_.quantities();
        storage::MorselAllocator allocator(table_.row_count(), morsel_size_);
        concurrency::AtomicAccumulator<std::int64_t> global_sum(0);

        #pragma omp parallel
        {
            std::int64_t local_sum = 0;
            while (auto morsel_opt = allocator.get_next_morsel()) {
                const auto& morsel = *morsel_opt;
                for (row_id_t r = morsel.start_row; r < morsel.end_row; ++r) {
                    if (cats[r] == target_category) {
                        local_sum += qty[r];
                    }
                }
            }
            global_sum.add(local_sum);
        }
        return global_sum.load();
    }

    std::int64_t OmpAggregator::sum_quantity_where_category_simd(std::int32_t target_category) const noexcept {
#if defined(PQE_SIMD_AVX2)
        const auto cats = table_.category_ids();
        const auto qty = table_.quantities();
        storage::MorselAllocator allocator(table_.row_count(), morsel_size_);
        concurrency::AtomicAccumulator<std::int64_t> global_sum(0);

        #pragma omp parallel
        {
            std::int64_t local_sum = 0;
            const __m256i v_target = _mm256_set1_epi32(target_category);

            while (auto morsel_opt = allocator.get_next_morsel()) {
                const auto& morsel = *morsel_opt;
                row_id_t r = morsel.start_row;

                __m256i v_acc = _mm256_setzero_si256();

                for (; r + 8 <= morsel.end_row; r += 8) {
                    __m256i v_c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&cats[r]));
                    __m256i v_q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&qty[r]));
                    __m256i v_mask = _mm256_cmpeq_epi32(v_c, v_target);
                    __m256i v_match_q = _mm256_and_si256(v_q, v_mask);
                    v_acc = _mm256_add_epi32(v_acc, v_match_q);
                }

                // Horizontal reduction of v_acc into local_sum using unaligned store
                std::int32_t buf[8];
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(buf), v_acc);
                for (int k = 0; k < 8; ++k) {
                    local_sum += buf[k];
                }

                for (; r < morsel.end_row; ++r) {
                    if (cats[r] == target_category) {
                        local_sum += qty[r];
                    }
                }
            }
            global_sum.add(local_sum);
        }
        return global_sum.load();
#else
        return sum_quantity_where_category(target_category);
#endif
    }

    ScalarAggregateResult OmpAggregator::aggregate_price() const noexcept {
        const auto prices = table_.prices();
        storage::MorselAllocator allocator(table_.row_count(), morsel_size_);

        concurrency::AtomicAccumulator<std::size_t> total_count(0);
        concurrency::AtomicAccumulator<double> total_sum(0.0);
        concurrency::AtomicAccumulator<double> global_min(std::numeric_limits<double>::infinity());
        concurrency::AtomicAccumulator<double> global_max(-std::numeric_limits<double>::infinity());

        #pragma omp parallel
        {
            std::size_t local_count = 0;
            double local_sum = 0.0;
            double local_min = std::numeric_limits<double>::infinity();
            double local_max = -std::numeric_limits<double>::infinity();

            while (auto morsel_opt = allocator.get_next_morsel()) {
                const auto& morsel = *morsel_opt;
                for (row_id_t r = morsel.start_row; r < morsel.end_row; ++r) {
                    double p = prices[r];
                    local_count++;
                    local_sum += p;
                    if (p < local_min) local_min = p;
                    if (p > local_max) local_max = p;
                }
            }

            total_count.add(local_count);
            total_sum.add(local_sum);
            global_min.update_min(local_min);
            global_max.update_max(local_max);
        }

        ScalarAggregateResult res;
        res.count = total_count.load();
        res.sum = total_sum.load();
        res.avg = (res.count > 0) ? (res.sum / static_cast<double>(res.count)) : 0.0;
        res.min = (res.count > 0) ? global_min.load() : 0.0; // match SeqAggregator on empty input
        res.max = (res.count > 0) ? global_max.load() : 0.0;
        return res;
    }

    ScalarAggregateResult OmpAggregator::aggregate_price(const std::vector<row_id_t>& selection) const noexcept {
        const auto prices = table_.prices();

        concurrency::AtomicAccumulator<std::size_t> total_count(0);
        concurrency::AtomicAccumulator<double> total_sum(0.0);
        concurrency::AtomicAccumulator<double> global_min(std::numeric_limits<double>::infinity());
        concurrency::AtomicAccumulator<double> global_max(-std::numeric_limits<double>::infinity());

        const auto chunk = static_cast<int>(std::min<std::size_t>(morsel_size_, 1u << 30));

        #pragma omp parallel
        {
            std::size_t local_count = 0;
            double local_sum = 0.0;
            double local_min = std::numeric_limits<double>::infinity();
            double local_max = -std::numeric_limits<double>::infinity();

            #pragma omp for schedule(dynamic, chunk)
            for (std::int64_t i = 0; i < static_cast<std::int64_t>(selection.size()); ++i) { // signed: MSVC OpenMP 2.0
                double p = prices[selection[i]];
                local_count++;
                local_sum += p;
                if (p < local_min) local_min = p;
                if (p > local_max) local_max = p;
            }

            total_count.add(local_count);
            total_sum.add(local_sum);
            global_min.update_min(local_min);
            global_max.update_max(local_max);
        }

        ScalarAggregateResult res;
        res.count = total_count.load();
        res.sum = total_sum.load();
        res.avg = (res.count > 0) ? (res.sum / static_cast<double>(res.count)) : 0.0;
        res.min = (res.count > 0) ? global_min.load() : 0.0; // match SeqAggregator on empty input
        res.max = (res.count > 0) ? global_max.load() : 0.0;
        return res;
    }

    double OmpAggregator::sum_net_sales() const noexcept {
        const auto prices = table_.prices();
        const auto discounts = table_.discounts();
        const auto qty = table_.quantities();
        storage::MorselAllocator allocator(table_.row_count(), morsel_size_);
        concurrency::AtomicAccumulator<double> global_sum(0.0);

        #pragma omp parallel
        {
            double local_sum = 0.0;
            while (auto morsel_opt = allocator.get_next_morsel()) {
                const auto& morsel = *morsel_opt;
                for (row_id_t r = morsel.start_row; r < morsel.end_row; ++r) {
                    local_sum += static_cast<double>(prices[r]) * (1.0 - static_cast<double>(discounts[r])) * static_cast<double>(qty[r]);
                }
            }
            global_sum.add(local_sum);
        }
        return global_sum.load();
    }

    double OmpAggregator::sum_net_sales(const std::vector<row_id_t>& selection) const noexcept {
        const auto prices = table_.prices();
        const auto discounts = table_.discounts();
        const auto qty = table_.quantities();
        concurrency::AtomicAccumulator<double> global_sum(0.0);

        const auto chunk = static_cast<int>(std::min<std::size_t>(morsel_size_, 1u << 30));

        #pragma omp parallel
        {
            double local_sum = 0.0;
            #pragma omp for schedule(dynamic, chunk)
            for (std::int64_t i = 0; i < static_cast<std::int64_t>(selection.size()); ++i) { // signed: MSVC OpenMP 2.0
                row_id_t r = selection[i];
                local_sum += static_cast<double>(prices[r]) * (1.0 - static_cast<double>(discounts[r])) * static_cast<double>(qty[r]);
            }
            global_sum.add(local_sum);
        }
        return global_sum.load();
    }

    // =========================================================================
    // HARDWARE SIMD VECTORIZATION IMPLEMENTATIONS
    // =========================================================================

    std::string_view OmpAggregator::get_simd_architecture_name() noexcept {
#if defined(PQE_SIMD_AVX2)
        return "AVX2";
#elif defined(PQE_SIMD_NEON)
        return "NEON";
#else
        return "NONE";
#endif
    }

#if defined(PQE_SIMD_AVX2) || defined(PQE_SIMD_NEON)
    namespace {
#if defined(PQE_SIMD_AVX2)
        constexpr std::int64_t kLanes = 8;
        using vf32 = __m256;
        using vf64 = __m256d;
        inline vf64 zero_pd() noexcept { return _mm256_setzero_pd(); }
        inline vf32 splat_ps(float x) noexcept { return _mm256_set1_ps(x); }
        inline vf32 load_ps(const float* p) noexcept { return _mm256_loadu_ps(p); }
        inline vf32 min_ps(vf32 a, vf32 b) noexcept { return _mm256_min_ps(a, b); }
        inline vf32 max_ps(vf32 a, vf32 b) noexcept { return _mm256_max_ps(a, b); }
        inline vf32 gather_ps(const float* base, const row_id_t* idx) noexcept {
            const __m256i v_idx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(idx));
            return _mm256_i32gather_ps(base, v_idx, 4);
        }
        inline void net_sales_dense(const float* p, const float* d, const std::int32_t* q,
                                    vf64& lo, vf64& hi) noexcept {
            add_net_sales(_mm256_loadu_ps(p), _mm256_loadu_ps(d),
                          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q)), lo, hi);
        }
        inline void net_sales_gather(const float* p, const float* d, const std::int32_t* q,
                                     const row_id_t* idx, vf64& lo, vf64& hi) noexcept {
            const __m256i v_idx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(idx));
            add_net_sales(_mm256_i32gather_ps(p, v_idx, 4), _mm256_i32gather_ps(d, v_idx, 4),
                          _mm256_i32gather_epi32(q, v_idx, 4), lo, hi);
        }
#else
        constexpr std::int64_t kLanes = 4;
        using vf32 = float32x4_t;
        using vf64 = float64x2_t;
        inline vf64 zero_pd() noexcept { return vdupq_n_f64(0.0); }
        inline vf32 splat_ps(float x) noexcept { return vdupq_n_f32(x); }
        inline vf32 load_ps(const float* p) noexcept { return vld1q_f32(p); }
        inline vf32 min_ps(vf32 a, vf32 b) noexcept { return vminq_f32(a, b); }
        inline vf32 max_ps(vf32 a, vf32 b) noexcept { return vmaxq_f32(a, b); }
        inline vf32 gather_ps(const float* base, const row_id_t* idx) noexcept {
            const float g[4] = {base[idx[0]], base[idx[1]], base[idx[2]], base[idx[3]]};
            return vld1q_f32(g);
        }
        inline void net_sales_dense(const float* p, const float* d, const std::int32_t* q,
                                    vf64& lo, vf64& hi) noexcept {
            add_net_sales(vld1q_f32(p), vld1q_f32(d), vld1q_s32(q), lo, hi);
        }
        inline void net_sales_gather(const float* p, const float* d, const std::int32_t* q,
                                     const row_id_t* idx, vf64& lo, vf64& hi) noexcept {
            const float pg[4] = {p[idx[0]], p[idx[1]], p[idx[2]], p[idx[3]]};
            const float dg[4] = {d[idx[0]], d[idx[1]], d[idx[2]], d[idx[3]]};
            const std::int32_t qg[4] = {q[idx[0]], q[idx[1]], q[idx[2]], q[idx[3]]};
            add_net_sales(vld1q_f32(pg), vld1q_f32(dg), vld1q_s32(qg), lo, hi);
        }
#endif

        // COUNT/SUM/MIN/MAX over prices[row(i)] for i in [0, n), where row(i)
        // is i itself (dense) or selection[i] (gather).
        ScalarAggregateResult aggregate_price_kernel(const float* prices, const row_id_t* selection,
                                                     std::size_t n) noexcept {
            concurrency::AtomicAccumulator<std::size_t> total_count(0);
            concurrency::AtomicAccumulator<double> total_sum(0.0);
            concurrency::AtomicAccumulator<double> global_min(std::numeric_limits<double>::infinity());
            concurrency::AtomicAccumulator<double> global_max(-std::numeric_limits<double>::infinity());
            const auto n64 = static_cast<std::int64_t>(n);

            #pragma omp parallel
            {
                std::size_t local_count = 0;
                double local_sum = 0.0;
                double local_min = std::numeric_limits<double>::infinity();
                double local_max = -std::numeric_limits<double>::infinity();
                vf64 sum_lo = zero_pd();
                vf64 sum_hi = zero_pd();
                vf32 v_min = splat_ps(std::numeric_limits<float>::infinity());
                vf32 v_max = splat_ps(-std::numeric_limits<float>::infinity());

                #pragma omp for schedule(static)
                for (std::int64_t i = 0; i < n64; i += kLanes) {
                    if (i + kLanes <= n64) {
                        const vf32 v = selection ? gather_ps(prices, selection + i) : load_ps(prices + i);
                        add_ps_as_pd(v, sum_lo, sum_hi);
                        v_min = min_ps(v_min, v);
                        v_max = max_ps(v_max, v);
                        local_count += kLanes;
                    } else {
                        for (std::int64_t j = i; j < n64; ++j) {
                            const double p = prices[selection ? selection[j] : static_cast<row_id_t>(j)];
                            local_sum += p;
                            if (p < local_min) local_min = p;
                            if (p > local_max) local_max = p;
                            local_count++;
                        }
                    }
                }

                local_sum += hsum_pd(sum_lo, sum_hi);
                local_min = std::min(local_min, static_cast<double>(hmin_ps(v_min)));
                local_max = std::max(local_max, static_cast<double>(hmax_ps(v_max)));

                total_count.add(local_count);
                total_sum.add(local_sum);
                global_min.update_min(local_min);
                global_max.update_max(local_max);
            }

            ScalarAggregateResult res;
            res.count = total_count.load();
            res.sum = total_sum.load();
            res.avg = (res.count > 0) ? (res.sum / static_cast<double>(res.count)) : 0.0;
            res.min = (res.count > 0) ? global_min.load() : 0.0; // match SeqAggregator on empty input
            res.max = (res.count > 0) ? global_max.load() : 0.0;
            return res;
        }

        // SUM(price * (1 - discount) * quantity), dense or over a selection.
        double net_sales_kernel(const float* prices, const float* discounts, const std::int32_t* qty,
                                const row_id_t* selection, std::size_t n) noexcept {
            concurrency::AtomicAccumulator<double> global_sum(0.0);
            const auto n64 = static_cast<std::int64_t>(n);

            #pragma omp parallel
            {
                double local_sum = 0.0;
                vf64 sum_lo = zero_pd();
                vf64 sum_hi = zero_pd();

                #pragma omp for schedule(static)
                for (std::int64_t i = 0; i < n64; i += kLanes) {
                    if (i + kLanes <= n64) {
                        if (selection) {
                            net_sales_gather(prices, discounts, qty, selection + i, sum_lo, sum_hi);
                        } else {
                            net_sales_dense(prices + i, discounts + i, qty + i, sum_lo, sum_hi);
                        }
                    } else {
                        for (std::int64_t j = i; j < n64; ++j) {
                            const row_id_t r = selection ? selection[j] : static_cast<row_id_t>(j);
                            local_sum += static_cast<double>(prices[r]) * (1.0 - static_cast<double>(discounts[r])) * static_cast<double>(qty[r]);
                        }
                    }
                }

                local_sum += hsum_pd(sum_lo, sum_hi);
                global_sum.add(local_sum);
            }
            return global_sum.load();
        }
    } // namespace
#endif

    ScalarAggregateResult OmpAggregator::aggregate_price_simd() const noexcept {
#if defined(PQE_SIMD_AVX2) || defined(PQE_SIMD_NEON)
        return aggregate_price_kernel(table_.prices().data(), nullptr, table_.row_count());
#else
        return aggregate_price();
#endif
    }

    ScalarAggregateResult OmpAggregator::aggregate_price_simd(const std::vector<row_id_t>& selection) const noexcept {
#if defined(PQE_SIMD_AVX2) || defined(PQE_SIMD_NEON)
        return aggregate_price_kernel(table_.prices().data(), selection.data(), selection.size());
#else
        return aggregate_price(selection);
#endif
    }

    double OmpAggregator::sum_net_sales_simd() const noexcept {
#if defined(PQE_SIMD_AVX2) || defined(PQE_SIMD_NEON)
        return net_sales_kernel(table_.prices().data(), table_.discounts().data(),
                                table_.quantities().data(), nullptr, table_.row_count());
#else
        return sum_net_sales();
#endif
    }

    double OmpAggregator::sum_net_sales_simd(const std::vector<row_id_t>& selection) const noexcept {
#if defined(PQE_SIMD_AVX2) || defined(PQE_SIMD_NEON)
        return net_sales_kernel(table_.prices().data(), table_.discounts().data(),
                                table_.quantities().data(), selection.data(), selection.size());
#else
        return sum_net_sales(selection);
#endif
    }

} // namespace pqe::execution::parallel
