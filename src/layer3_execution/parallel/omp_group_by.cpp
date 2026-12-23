#include "pqe/layer3_execution/parallel/omp_group_by.hpp"
#include "pqe/layer1_storage/morsel_allocator.hpp"

#include <omp.h>
#include <algorithm>
#include <limits>
#include <array>

namespace pqe::execution::parallel {

    namespace {
        // Cache-line aligned direct array slot for ultra-fast L1 cache aggregation
        struct alignas(64) FastGroupSlot {
            std::size_t count{0};
            std::int64_t sum_quantity{0};
            double sum_price{0.0};
            double min_price{std::numeric_limits<double>::infinity()};
            double max_price{-std::numeric_limits<double>::infinity()};
            bool active{false};

            inline void update(std::int32_t qty, float price) noexcept {
                count++;
                sum_quantity += qty;
                sum_price += static_cast<double>(price);
                if (static_cast<double>(price) < min_price) min_price = static_cast<double>(price);
                if (static_cast<double>(price) > max_price) max_price = static_cast<double>(price);
                active = true;
            }
        };

        constexpr std::size_t FAST_SLOT_CAPACITY = 256;
    }

    OmpGroupBy::OmpGroupBy(const storage::ColumnarTable& table, std::size_t morsel_size) noexcept
        : table_(table), morsel_size_(morsel_size == 0 ? pqe::DEFAULT_MORSEL_SIZE : morsel_size) {}

    std::unordered_map<std::int32_t, GroupMetrics> OmpGroupBy::group_by_category() const {
        const auto cats = table_.category_ids();
        const auto qty = table_.quantities();
        const auto prices = table_.prices();
        
        storage::MorselAllocator allocator(table_.row_count(), morsel_size_);
        
        // Direct-Mapped Flat Array Aggregation for Low-to-Medium Cardinality Keys
        std::vector<std::array<FastGroupSlot, FAST_SLOT_CAPACITY>> thread_slots;
        std::vector<std::unordered_map<std::int32_t, GroupMetrics>> thread_overflows;
        
        #pragma omp parallel
        {
            int thread_id = omp_get_thread_num();
            int num_threads = omp_get_num_threads();
            
            #pragma omp single
            {
                thread_slots.resize(num_threads);
                thread_overflows.resize(num_threads);
            }
            
            auto& local_slots = thread_slots[thread_id];
            auto& local_overflow = thread_overflows[thread_id];
            
            while (auto morsel_opt = allocator.get_next_morsel()) {
                const auto& morsel = *morsel_opt;
                for (row_id_t r = morsel.start_row; r < morsel.end_row; ++r) {
                    std::int32_t c = cats[r];
                    if (static_cast<std::uint32_t>(c) < FAST_SLOT_CAPACITY) {
                        local_slots[c].update(qty[r], prices[r]);
                    } else {
                        local_overflow[c].update(qty[r], prices[r]);
                    }
                }
            }
        }
        
        // Merge direct-mapped thread-local arrays (Extremely fast, pure L1 cache hit)
        std::unordered_map<std::int32_t, GroupMetrics> final_map;
        for (std::size_t c = 0; c < FAST_SLOT_CAPACITY; ++c) {
            bool found = false;
            GroupMetrics gm{};
            for (const auto& ts : thread_slots) {
                if (ts[c].active) {
                    gm.count += ts[c].count;
                    gm.sum_quantity += ts[c].sum_quantity;
                    gm.sum_price += ts[c].sum_price;
                    if (ts[c].min_price < gm.min_price) gm.min_price = ts[c].min_price;
                    if (ts[c].max_price > gm.max_price) gm.max_price = ts[c].max_price;
                    found = true;
                }
            }
            if (found) {
                final_map[static_cast<std::int32_t>(c)] = gm;
            }
        }

        // Merge any overflow keys (if any keys exceeded FAST_SLOT_CAPACITY)
        for (const auto& t_map : thread_overflows) {
            for (const auto& [cat_id, metrics] : t_map) {
                auto& gm = final_map[cat_id];
                gm.count += metrics.count;
                gm.sum_quantity += metrics.sum_quantity;
                gm.sum_price += metrics.sum_price;
                if (metrics.min_price < gm.min_price) gm.min_price = metrics.min_price;
                if (metrics.max_price > gm.max_price) gm.max_price = metrics.max_price;
            }
        }
        
        return final_map;
    }

    std::unordered_map<std::int32_t, GroupMetrics> OmpGroupBy::group_by_category(
        const std::vector<row_id_t>& selection) const {
        const auto cats = table_.category_ids();
        const auto qty = table_.quantities();
        const auto prices = table_.prices();
        
        std::vector<std::array<FastGroupSlot, FAST_SLOT_CAPACITY>> thread_slots;
        std::vector<std::unordered_map<std::int32_t, GroupMetrics>> thread_overflows;
        
        const auto chunk = static_cast<int>(std::min<std::size_t>(morsel_size_, 1u << 30));
        
        #pragma omp parallel
        {
            int thread_id = omp_get_thread_num();
            int num_threads = omp_get_num_threads();
            
            #pragma omp single
            {
                thread_slots.resize(num_threads);
                thread_overflows.resize(num_threads);
            }
            
            auto& local_slots = thread_slots[thread_id];
            auto& local_overflow = thread_overflows[thread_id];
            
            #pragma omp for schedule(dynamic, chunk)
            for (std::int64_t i = 0; i < static_cast<std::int64_t>(selection.size()); ++i) { // signed: MSVC OpenMP 2.0
                row_id_t r = selection[i];
                std::int32_t c = cats[r];
                if (static_cast<std::uint32_t>(c) < FAST_SLOT_CAPACITY) {
                    local_slots[c].update(qty[r], prices[r]);
                } else {
                    local_overflow[c].update(qty[r], prices[r]);
                }
            }
        }
        
        // Merge direct-mapped thread-local arrays
        std::unordered_map<std::int32_t, GroupMetrics> final_map;
        for (std::size_t c = 0; c < FAST_SLOT_CAPACITY; ++c) {
            bool found = false;
            GroupMetrics gm{};
            for (const auto& ts : thread_slots) {
                if (ts[c].active) {
                    gm.count += ts[c].count;
                    gm.sum_quantity += ts[c].sum_quantity;
                    gm.sum_price += ts[c].sum_price;
                    if (ts[c].min_price < gm.min_price) gm.min_price = ts[c].min_price;
                    if (ts[c].max_price > gm.max_price) gm.max_price = ts[c].max_price;
                    found = true;
                }
            }
            if (found) {
                final_map[static_cast<std::int32_t>(c)] = gm;
            }
        }

        // Merge any overflow keys
        for (const auto& t_map : thread_overflows) {
            for (const auto& [cat_id, metrics] : t_map) {
                auto& gm = final_map[cat_id];
                gm.count += metrics.count;
                gm.sum_quantity += metrics.sum_quantity;
                gm.sum_price += metrics.sum_price;
                if (metrics.min_price < gm.min_price) gm.min_price = metrics.min_price;
                if (metrics.max_price > gm.max_price) gm.max_price = metrics.max_price;
            }
        }
        
        return final_map;
    }

    std::vector<GroupResultRow> OmpGroupBy::group_by_category_sorted() const {
        auto map = group_by_category();
        std::vector<GroupResultRow> result;
        result.reserve(map.size());
        for (const auto& [cat_id, metrics] : map) {
            result.push_back({cat_id, metrics});
        }
        std::sort(result.begin(), result.end(), [](const auto& a, const auto& b) {
            return a.category_id < b.category_id;
        });
        return result;
    }

    std::vector<GroupResultRow> OmpGroupBy::group_by_category_sorted(
        const std::vector<row_id_t>& selection) const {
        auto map = group_by_category(selection);
        std::vector<GroupResultRow> result;
        result.reserve(map.size());
        for (const auto& [cat_id, metrics] : map) {
            result.push_back({cat_id, metrics});
        }
        std::sort(result.begin(), result.end(), [](const auto& a, const auto& b) {
            return a.category_id < b.category_id;
        });
        return result;
    }

} // namespace pqe::execution::parallel
