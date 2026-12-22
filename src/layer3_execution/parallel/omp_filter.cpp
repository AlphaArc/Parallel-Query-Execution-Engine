#include "pqe/layer3_execution/parallel/omp_filter.hpp"
#include "pqe/layer1_storage/morsel_allocator.hpp"

#include <omp.h>

#include <algorithm>
#include <bit>

#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace pqe::execution::parallel {

    namespace {
        // Concatenates per-morsel results in morsel order, so the selection
        // vector is ascending and identical to the sequential filter's output
        // no matter which thread claimed which morsel.
        std::vector<row_id_t> concat(std::vector<std::vector<row_id_t>>& parts) {
            std::size_t total = 0;
            for (const auto& p : parts) total += p.size();
            std::vector<row_id_t> out;
            out.reserve(total);
            for (auto& p : parts) {
                out.insert(out.end(), p.begin(), p.end());
                std::vector<row_id_t>().swap(p);
            }
            return out;
        }

        // Runs body(start_row, end_row, out) for every morsel on the OpenMP
        // team; each morsel's matches land only in its own output slot.
        template <typename Body>
        std::vector<row_id_t> filter_by_morsel(std::size_t total_rows, std::size_t morsel_size, Body&& body) {
            storage::MorselAllocator allocator(total_rows, morsel_size);
            std::vector<std::vector<row_id_t>> parts(allocator.morsel_count());

            #pragma omp parallel
            {
                // Reused per-thread buffer; each morsel's matches are then
                // copied into an exactly sized slot.
                std::vector<row_id_t> scratch;
                scratch.reserve(allocator.morsel_size());
                while (auto morsel_opt = allocator.get_next_morsel()) {
                    const auto& morsel = *morsel_opt;
                    scratch.clear();
                    body(morsel.start_row, morsel.end_row, scratch);
                    parts[morsel.morsel_id].assign(scratch.begin(), scratch.end());
                }
            }
            return concat(parts);
        }

#ifdef __AVX2__
        // Appends r + i for every set bit i of an 8-bit lane mask.
        inline void emit_mask(std::vector<row_id_t>& out, row_id_t r, int mask) {
            if (mask == 0xFF) {
                for (row_id_t k = 0; k < 8; ++k) out.push_back(r + k);
                return;
            }
            while (mask > 0) {
                out.push_back(r + static_cast<row_id_t>(std::countr_zero(static_cast<unsigned>(mask))));
                mask &= (mask - 1);
            }
        }
#endif
    } // namespace

    OmpFilter::OmpFilter(const storage::ColumnarTable& table, std::size_t morsel_size) noexcept
        : table_(table), morsel_size_(morsel_size == 0 ? pqe::DEFAULT_MORSEL_SIZE : morsel_size) {}

    std::vector<row_id_t> OmpFilter::filter(
        const std::function<bool(row_id_t)>& predicate) const {
        return filter_by_morsel(table_.row_count(), morsel_size_,
            [&](row_id_t start, row_id_t end, std::vector<row_id_t>& out) {
                for (row_id_t r = start; r < end; ++r) {
                    if (predicate(r)) out.push_back(r);
                }
            });
    }

    std::vector<row_id_t> OmpFilter::filter_subset(
        const std::vector<row_id_t>& input_selection,
        const std::function<bool(row_id_t)>& predicate) const {
        // Morsels here are ranges of positions in the input selection.
        return filter_by_morsel(input_selection.size(), morsel_size_,
            [&](row_id_t start, row_id_t end, std::vector<row_id_t>& out) {
                for (row_id_t i = start; i < end; ++i) {
                    const row_id_t r = input_selection[i];
                    if (predicate(r)) out.push_back(r);
                }
            });
    }

    std::vector<row_id_t> OmpFilter::filter_quantity_gt(std::int32_t threshold) const {
        const auto qty = table_.quantities();
        return filter_by_morsel(table_.row_count(), morsel_size_,
            [&](row_id_t start, row_id_t end, std::vector<row_id_t>& out) {
                row_id_t r = start;
#ifdef __AVX2__
                const __m256i v_thresh = _mm256_set1_epi32(threshold);
                for (; r + 8 <= end; r += 8) {
                    const __m256i v_q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&qty[r]));
                    const __m256i v_cmp = _mm256_cmpgt_epi32(v_q, v_thresh);
                    emit_mask(out, r, _mm256_movemask_ps(_mm256_castsi256_ps(v_cmp)));
                }
#endif
                for (; r < end; ++r) {
                    if (qty[r] > threshold) out.push_back(r);
                }
            });
    }

    std::vector<row_id_t> OmpFilter::filter_category_eq(std::int32_t target_category) const {
        const auto cats = table_.category_ids();
        return filter_by_morsel(table_.row_count(), morsel_size_,
            [&](row_id_t start, row_id_t end, std::vector<row_id_t>& out) {
                row_id_t r = start;
#ifdef __AVX2__
                const __m256i v_target = _mm256_set1_epi32(target_category);
                for (; r + 8 <= end; r += 8) {
                    const __m256i v_c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&cats[r]));
                    const __m256i v_cmp = _mm256_cmpeq_epi32(v_c, v_target);
                    emit_mask(out, r, _mm256_movemask_ps(_mm256_castsi256_ps(v_cmp)));
                }
#endif
                for (; r < end; ++r) {
                    if (cats[r] == target_category) out.push_back(r);
                }
            });
    }

    std::vector<row_id_t> OmpFilter::filter_quantity_and_category(
        std::int32_t quantity_gt, std::int32_t category_eq) const {
        const auto qty = table_.quantities();
        const auto cats = table_.category_ids();
        return filter_by_morsel(table_.row_count(), morsel_size_,
            [&](row_id_t start, row_id_t end, std::vector<row_id_t>& out) {
                row_id_t r = start;
#ifdef __AVX2__
                const __m256i v_q_thresh = _mm256_set1_epi32(quantity_gt);
                const __m256i v_c_target = _mm256_set1_epi32(category_eq);
                for (; r + 8 <= end; r += 8) {
                    const __m256i v_q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&qty[r]));
                    const __m256i v_c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&cats[r]));
                    const __m256i v_both = _mm256_and_si256(_mm256_cmpgt_epi32(v_q, v_q_thresh),
                                                            _mm256_cmpeq_epi32(v_c, v_c_target));
                    emit_mask(out, r, _mm256_movemask_ps(_mm256_castsi256_ps(v_both)));
                }
#endif
                for (; r < end; ++r) {
                    if (qty[r] > quantity_gt && cats[r] == category_eq) out.push_back(r);
                }
            });
    }

} // namespace pqe::execution::parallel
