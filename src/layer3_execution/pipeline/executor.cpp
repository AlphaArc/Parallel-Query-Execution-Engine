#include "pqe/layer3_execution/pipeline/executor.hpp"

#include "pqe/layer2_planner/binder.hpp"
#include "pqe/layer3_execution/pipeline/expression_executor.hpp"

#include <omp.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>

namespace pqe::execution::pipeline {

    using query::AggKind;
    using query::BoundAggregate;
    using query::PhysicalPlan;
    using query::SinkKind;
    using query::Value;

    namespace {

        // ------------------------------------------------------ aggregate state
        struct AggState {
            std::int64_t count{0};
            std::uint64_t isum{0};      // unsigned: wraps instead of overflowing (UB)
            double fsum{0.0};
            std::int64_t imin{std::numeric_limits<std::int64_t>::max()};
            std::int64_t imax{std::numeric_limits<std::int64_t>::min()};
            double fmin{std::numeric_limits<double>::infinity()};
            double fmax{-std::numeric_limits<double>::infinity()};
        };

        void combine(AggState& into, const AggState& from) noexcept {
            into.count += from.count;
            into.isum += from.isum;
            into.fsum += from.fsum;
            into.imin = std::min(into.imin, from.imin);
            into.imax = std::max(into.imax, from.imax);
            into.fmin = std::min(into.fmin, from.fmin);
            into.fmax = std::max(into.fmax, from.fmax);
        }

        Value finalize(const BoundAggregate& a, const AggState& s) {
            const bool fp = a.output_type == LogicalType::FLOAT64;
            const bool is_count = a.kind == AggKind::COUNT_STAR || a.kind == AggKind::COUNT;
            if (s.count == 0 && !is_count) return Value::null_of(a.output_type);   // no input rows
            switch (a.kind) {
                case AggKind::COUNT_STAR:
                case AggKind::COUNT:
                    return Value::int64(s.count);
                case AggKind::SUM:
                    return fp ? Value::float64(s.fsum) : Value::int64(static_cast<std::int64_t>(s.isum));
                case AggKind::MIN:
                    return fp ? Value::float64(s.fmin) : Value::int64(s.imin);
                case AggKind::MAX:
                    return fp ? Value::float64(s.fmax) : Value::int64(s.imax);
                case AggKind::AVG: {
                    const double total = a.input_type == LogicalType::FLOAT64
                                             ? s.fsum
                                             : static_cast<double>(static_cast<std::int64_t>(s.isum));
                    return Value::float64(total / static_cast<double>(s.count));
                }
            }
            return Value{};
        }

        // Calls body(load) with a loader for a constant or a vector input, so
        // the per-row loops do not branch on constness.
        template <class T, class Body>
        void with_input(const EvalVec& v, Body&& body) {
            if (v.is_const) {
                const T c = query::value_get<T>(v.constant);
                body([c](std::size_t) { return c; });
            } else {
                const T* x = v.as<T>();
                body([x](std::size_t i) { return x[i]; });
            }
        }

        // Ungrouped update of one aggregate over the active rows of a vector.
        // Each aggregate is its own tight loop over data that is still in L1.
        template <class T>
        void update_one(AggKind kind, const EvalVec& v, SelView s, AggState& st) {
            st.count += static_cast<std::int64_t>(s.n);
            if (kind == AggKind::COUNT_STAR || kind == AggKind::COUNT) return;
            with_input<T>(v, [&](auto load) {
                if constexpr (std::is_same_v<T, double>) {
                    if (kind == AggKind::SUM || kind == AggKind::AVG) {
                        double acc = st.fsum;
                        for_each_active(s, [&](std::size_t i) { acc += load(i); });
                        st.fsum = acc;
                    } else if (kind == AggKind::MIN) {
                        double m = st.fmin;
                        for_each_active(s, [&](std::size_t i) { m = std::min(m, load(i)); });
                        st.fmin = m;
                    } else {
                        double m = st.fmax;
                        for_each_active(s, [&](std::size_t i) { m = std::max(m, load(i)); });
                        st.fmax = m;
                    }
                } else {
                    if (kind == AggKind::SUM || kind == AggKind::AVG) {
                        std::uint64_t acc = st.isum;
                        for_each_active(s, [&](std::size_t i) { acc += static_cast<std::uint64_t>(load(i)); });
                        st.isum = acc;
                    } else if (kind == AggKind::MIN) {
                        std::int64_t m = st.imin;
                        for_each_active(s, [&](std::size_t i) { m = std::min<std::int64_t>(m, load(i)); });
                        st.imin = m;
                    } else {
                        std::int64_t m = st.imax;
                        for_each_active(s, [&](std::size_t i) { m = std::max<std::int64_t>(m, load(i)); });
                        st.imax = m;
                    }
                }
            });
        }

        // Grouped update: row i goes to group gid[i].
        template <class T>
        void update_grouped(AggKind kind, const EvalVec& v, SelView s, const std::uint32_t* gid,
                            AggState* states, std::size_t stride, std::size_t agg) {
            auto at = [&](std::size_t i) -> AggState& { return states[static_cast<std::size_t>(gid[i]) * stride + agg]; };
            with_input<T>(v, [&](auto load) {
                if constexpr (std::is_same_v<T, double>) {
                    if (kind == AggKind::SUM || kind == AggKind::AVG) {
                        for_each_active(s, [&](std::size_t i) { auto& st = at(i); ++st.count; st.fsum += load(i); });
                    } else if (kind == AggKind::MIN) {
                        for_each_active(s, [&](std::size_t i) { auto& st = at(i); ++st.count; st.fmin = std::min(st.fmin, load(i)); });
                    } else if (kind == AggKind::MAX) {
                        for_each_active(s, [&](std::size_t i) { auto& st = at(i); ++st.count; st.fmax = std::max(st.fmax, load(i)); });
                    } else {
                        for_each_active(s, [&](std::size_t i) { ++at(i).count; });
                    }
                } else {
                    if (kind == AggKind::SUM || kind == AggKind::AVG) {
                        for_each_active(s, [&](std::size_t i) { auto& st = at(i); ++st.count; st.isum += static_cast<std::uint64_t>(load(i)); });
                    } else if (kind == AggKind::MIN) {
                        for_each_active(s, [&](std::size_t i) { auto& st = at(i); ++st.count; st.imin = std::min<std::int64_t>(st.imin, load(i)); });
                    } else if (kind == AggKind::MAX) {
                        for_each_active(s, [&](std::size_t i) { auto& st = at(i); ++st.count; st.imax = std::max<std::int64_t>(st.imax, load(i)); });
                    } else {
                        for_each_active(s, [&](std::size_t i) { ++at(i).count; });
                    }
                }
            });
        }

        // ------------------------------------------------------------- group keys
        using GroupKey = std::array<std::int64_t, query::MAX_GROUP_KEYS>;

        struct GroupKeyHash {
            std::size_t operator()(const GroupKey& k) const noexcept {
                std::uint64_t h = 0x9E3779B97F4A7C15ull;
                for (std::int64_t v : k) {
                    std::uint64_t x = static_cast<std::uint64_t>(v) + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
                    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
                    x ^= x >> 27; x *= 0x94D049BB133111EBull;
                    x ^= x >> 31;
                    h ^= x;
                }
                return static_cast<std::size_t>(h);
            }
        };

        using GroupIndex = std::unordered_map<GroupKey, std::uint32_t, GroupKeyHash>;

        // Flat open-addressing (linear probing) table from group key to group
        // id, used on the per-row hot path. Unlike std::unordered_map it does
        // not allocate a node per group or chase pointers, and it hashes only
        // the keys in use. Cleared in O(groups) between morsels.
        class GroupTable {
        public:
            explicit GroupTable(std::size_t num_keys = 1) : nk_(num_keys) { rebuild(16); }

            void clear() noexcept {
                for (std::uint32_t slot : used_) gid_[slot] = kEmpty;
                used_.clear();
            }

            // Group id of `key`; assigns `next_id` (and sets inserted) if new.
            std::uint32_t find_or_insert(const GroupKey& key, std::uint32_t next_id, bool& inserted) {
                std::size_t i = hash(key) & mask_;
                while (true) {
                    const std::uint32_t g = gid_[i];
                    if (g == kEmpty) break;
                    if (equal(keys_[i], key)) { inserted = false; return g; }
                    i = (i + 1) & mask_;
                }
                inserted = true;
                if ((used_.size() + 1) * 2 > gid_.size()) {      // keep load factor <= 1/2
                    grow();
                    return insert_new(key, next_id);
                }
                gid_[i] = next_id;
                keys_[i] = key;
                used_.push_back(static_cast<std::uint32_t>(i));
                return next_id;
            }

        private:
            static constexpr std::uint32_t kEmpty = 0xFFFFFFFFu;

            std::size_t hash(const GroupKey& k) const noexcept {
                std::uint64_t h = 0;
                for (std::size_t j = 0; j < nk_; ++j) h = (h ^ static_cast<std::uint64_t>(k[j])) * 0x9E3779B97F4A7C15ull;
                return static_cast<std::size_t>(h ^ (h >> 29));
            }
            bool equal(const GroupKey& a, const GroupKey& b) const noexcept {
                for (std::size_t j = 0; j < nk_; ++j) if (a[j] != b[j]) return false;
                return true;
            }
            std::uint32_t insert_new(const GroupKey& key, std::uint32_t id) {
                std::size_t i = hash(key) & mask_;
                while (gid_[i] != kEmpty) i = (i + 1) & mask_;
                gid_[i] = id;
                keys_[i] = key;
                used_.push_back(static_cast<std::uint32_t>(i));
                return id;
            }
            void rebuild(std::size_t capacity) {
                gid_.assign(capacity, kEmpty);
                keys_.assign(capacity, GroupKey{});
                mask_ = capacity - 1;
                used_.clear();
            }
            void grow() {
                std::vector<std::pair<GroupKey, std::uint32_t>> entries;
                entries.reserve(used_.size());
                for (std::uint32_t slot : used_) entries.emplace_back(keys_[slot], gid_[slot]);
                rebuild(gid_.size() * 2);
                for (const auto& [k, g] : entries) (void)insert_new(k, g);
            }

            std::size_t nk_;
            std::vector<std::uint32_t> gid_;
            std::vector<GroupKey> keys_;
            std::vector<std::uint32_t> used_;
            std::size_t mask_{0};
        };

        struct GroupPartial {
            std::vector<GroupKey> keys;
            std::vector<AggState> states;   // keys.size() * num_aggregates
        };

        // ------------------------------------------------------- pipeline driver

        // Calls sink.consume(local, chunk, sel, scratch) for each non-empty
        // filtered vector of each morsel, with begin/end_morsel around them.
        template <class Sink>
        void run_pipeline(const PhysicalPlan& plan, const storage::ColumnarTable& table,
                          const ExecOptions& opt, Sink& sink) {
            const std::size_t n = table.row_count();
            const std::size_t morsel = opt.morsel_size;
            const std::size_t vs = opt.vector_size;
            const auto num_morsels = static_cast<std::int64_t>((n + morsel - 1) / morsel);

            #pragma omp parallel
            {
                ExprScratch scratch;
                scratch.prepare(plan.num_slots, vs);
                DataChunk chunk;
                auto local = sink.make_local(vs);

                #pragma omp for schedule(dynamic, 1)
                for (std::int64_t m = 0; m < num_morsels; ++m) {
                    const std::size_t begin = static_cast<std::size_t>(m) * morsel;
                    const std::size_t end = std::min(n, begin + morsel);
                    sink.begin_morsel(local);
                    for (std::size_t v = begin; v < end; v += vs) {
                        const std::size_t cnt = std::min(vs, end - v);
                        load_chunk(table, plan.columns_used, static_cast<row_id_t>(v), cnt, chunk);
                        SelView sel{nullptr, cnt};
                        if (plan.filter) sel = select_rows(*plan.filter, chunk, sel, scratch);
                        if (sel.n > 0) sink.consume(local, chunk, sel, scratch);
                    }
                    sink.end_morsel(local, static_cast<std::size_t>(m));
                }
            }
        }

        std::size_t morsel_count(const storage::ColumnarTable& t, const ExecOptions& o) {
            return (t.row_count() + o.morsel_size - 1) / o.morsel_size;
        }

        // ------------------------------------------------------------------ sinks

        struct RowIdSink {
            std::vector<std::vector<row_id_t>> partials;

            struct Local { std::vector<row_id_t> buf; };
            Local make_local(std::size_t) const { return {}; }
            void begin_morsel(Local& l) const { l.buf.clear(); }
            void consume(Local& l, const DataChunk& c, SelView s, ExprScratch&) const {
                for (std::size_t k = 0; k < s.n; ++k) l.buf.push_back(c.base_row + static_cast<row_id_t>(s[k]));
            }
            void end_morsel(Local& l, std::size_t m) { partials[m].assign(l.buf.begin(), l.buf.end()); }
        };

        struct UngroupedSink {
            const PhysicalPlan& plan;
            std::vector<std::vector<AggState>> partials;

            struct Local { std::vector<AggState> states; std::vector<EvalVec> inputs; };
            Local make_local(std::size_t) const {
                return {std::vector<AggState>(plan.aggregates.size()), std::vector<EvalVec>(plan.agg_inputs.size())};
            }
            void begin_morsel(Local& l) const { std::fill(l.states.begin(), l.states.end(), AggState{}); }
            void consume(Local& l, const DataChunk& c, SelView s, ExprScratch& scratch) const {
                for (std::size_t i = 0; i < plan.agg_inputs.size(); ++i) {
                    l.inputs[i] = evaluate(*plan.agg_inputs[i], c, s, scratch);
                }
                for (std::size_t a = 0; a < plan.aggregates.size(); ++a) {
                    const auto& agg = plan.aggregates[a];
                    if (agg.input < 0) {
                        l.states[a].count += static_cast<std::int64_t>(s.n);
                        continue;
                    }
                    const EvalVec& v = l.inputs[static_cast<std::size_t>(agg.input)];
                    if (v.type == LogicalType::FLOAT64) update_one<double>(agg.kind, v, s, l.states[a]);
                    else update_one<std::int64_t>(agg.kind, v, s, l.states[a]);
                }
            }
            void end_morsel(Local& l, std::size_t m) { partials[m] = l.states; }
        };

        struct GroupedSink {
            const PhysicalPlan& plan;
            std::vector<GroupPartial> partials;
            bool dense{false};    // single integer key, dense lookup enabled

            static constexpr std::uint32_t kNoGroup = 0xFFFFFFFFu;

            struct Local {
                GroupTable index;
                std::vector<std::uint32_t> dense;   // key -> group id for small keys
                GroupPartial current;
                std::vector<std::uint32_t> gid;
                std::vector<EvalVec> keys;
                std::vector<EvalVec> inputs;
            };
            Local make_local(std::size_t vs) const {
                Local l;
                l.index = GroupTable(plan.group_keys.size());
                if (dense) l.dense.assign(DENSE_GROUP_LIMIT, kNoGroup);
                l.gid.resize(vs);
                l.keys.resize(plan.group_keys.size());
                l.inputs.resize(plan.agg_inputs.size());
                return l;
            }
            void begin_morsel(Local& l) const {
                if (dense) {
                    for (const auto& k : l.current.keys) {
                        if (static_cast<std::uint64_t>(k[0]) < DENSE_GROUP_LIMIT) l.dense[static_cast<std::size_t>(k[0])] = kNoGroup;
                    }
                }
                l.index.clear();
                l.current.keys.clear();
                l.current.states.clear();
            }
            void consume(Local& l, const DataChunk& c, SelView s, ExprScratch& scratch) const {
                const std::size_t nk = plan.group_keys.size();
                const std::size_t na = plan.aggregates.size();
                for (std::size_t k = 0; k < nk; ++k) l.keys[k] = evaluate(*plan.group_keys[k], c, s, scratch);
                for (std::size_t i = 0; i < plan.agg_inputs.size(); ++i) {
                    l.inputs[i] = evaluate(*plan.agg_inputs[i], c, s, scratch);
                }

                auto new_group = [&](const GroupKey& key) {
                    const auto g = static_cast<std::uint32_t>(l.current.keys.size());
                    l.current.keys.push_back(key);
                    l.current.states.resize(l.current.states.size() + na);
                    return g;
                };

                // Phase 1: group id per active row.
                if (dense) {
                    const EvalVec& kv = l.keys[0];
                    with_input<std::int64_t>(kv, [&](auto load) {
                        for_each_active(s, [&](std::size_t i) {
                            const std::int64_t k = load(i);
                            std::uint32_t g;
                            if (static_cast<std::uint64_t>(k) < DENSE_GROUP_LIMIT) {
                                g = l.dense[static_cast<std::size_t>(k)];
                                if (g == kNoGroup) {
                                    g = new_group(GroupKey{k});
                                    l.dense[static_cast<std::size_t>(k)] = g;
                                }
                            } else {
                                bool inserted = false;
                                g = l.index.find_or_insert(GroupKey{k}, static_cast<std::uint32_t>(l.current.keys.size()), inserted);
                                if (inserted) (void)new_group(GroupKey{k});
                            }
                            l.gid[i] = g;
                        });
                    });
                } else for_each_active(s, [&](std::size_t i) {
                    GroupKey key{};
                    for (std::size_t k = 0; k < nk; ++k) {
                        key[k] = l.keys[k].is_const ? l.keys[k].constant.i : l.keys[k].as<std::int64_t>()[i];
                    }
                    bool inserted = false;
                    const std::uint32_t g = l.index.find_or_insert(key, static_cast<std::uint32_t>(l.current.keys.size()), inserted);
                    if (inserted) (void)new_group(key);
                    l.gid[i] = g;
                });

                // Phase 2: one pass per aggregate.
                AggState* states = l.current.states.data();
                for (std::size_t a = 0; a < na; ++a) {
                    const auto& agg = plan.aggregates[a];
                    if (agg.input < 0) {
                        for_each_active(s, [&](std::size_t i) { ++states[static_cast<std::size_t>(l.gid[i]) * na + a].count; });
                        continue;
                    }
                    const EvalVec& v = l.inputs[static_cast<std::size_t>(agg.input)];
                    if (v.type == LogicalType::FLOAT64) update_grouped<double>(agg.kind, v, s, l.gid.data(), states, na, a);
                    else update_grouped<std::int64_t>(agg.kind, v, s, l.gid.data(), states, na, a);
                }
            }
            void end_morsel(Local& l, std::size_t m) { partials[m] = l.current; }
        };

        // Total order for sorting: numbers, then NaN, then NULL (as DuckDB
        // does for ascending order). std::sort needs NaN to have a place.
        int compare_values(const Value& a, const Value& b) noexcept {
            if (a.null || b.null) return static_cast<int>(a.null) - static_cast<int>(b.null);
            if (is_floating(a.type) || is_floating(b.type)) {
                const double x = a.as_double(), y = b.as_double();
                const bool xn = x != x, yn = y != y;
                if (xn || yn) return static_cast<int>(xn) - static_cast<int>(yn);
                return x < y ? -1 : (y < x ? 1 : 0);
            }
            return a.i < b.i ? -1 : (b.i < a.i ? 1 : 0);
        }

        // Sorted and limited order of `n` input rows; key(i, k) is sort key k of
        // row i. Ties keep the input order, so results are deterministic.
        template <class Key>
        std::vector<std::uint32_t> order_rows(const PhysicalPlan& plan, std::size_t n, const Key& key) {
            const std::size_t keep = plan.limit ? std::min(n, *plan.limit) : n;
            const std::size_t nk = plan.order_by.size();
            std::vector<std::uint32_t> order(nk == 0 ? keep : n);
            for (std::size_t i = 0; i < order.size(); ++i) order[i] = static_cast<std::uint32_t>(i);
            if (nk == 0) return order;

            std::vector<Value> keys(n * nk);
            #pragma omp parallel for schedule(static)
            for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
                for (std::size_t k = 0; k < nk; ++k) keys[static_cast<std::size_t>(i) * nk + k] = key(static_cast<std::size_t>(i), k);
            }
            std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(keep), order.end(),
                              [&](std::uint32_t x, std::uint32_t y) {
                for (std::size_t k = 0; k < nk; ++k) {
                    const int c = compare_values(keys[x * nk + k], keys[y * nk + k]);
                    if (c != 0) return plan.order_by[k].ascending ? c < 0 : c > 0;
                }
                return x < y;
            });
            order.resize(keep);
            return order;
        }

        // HAVING -> ORDER BY -> LIMIT -> SELECT list on the pipeline's result.
        void finish_result(const PhysicalPlan& plan, const storage::ColumnarTable& table, QueryResult& r) {
            if (r.is_row_ids && plan.projections.empty()) {
                if (!plan.order_by.empty() && !plan.order_by[0].ascending) std::reverse(r.row_ids.begin(), r.row_ids.end());
                if (plan.limit && r.row_ids.size() > *plan.limit) r.row_ids.resize(*plan.limit);
                return;
            }
            if (r.is_row_ids) {
                const std::vector<row_id_t> ids = std::move(r.row_ids);
                const auto order = order_rows(plan, ids.size(), [&](std::size_t i, std::size_t k) {
                    const auto& o = plan.order_by[k];
                    return o.expr ? query::evaluate_row(*o.expr, &table, ids[i]) : Value::int64(ids[i]);
                });
                r.row_ids.clear();
                r.is_row_ids = false;
                r.rows.resize(order.size());
                #pragma omp parallel for schedule(static)
                for (std::int64_t i = 0; i < static_cast<std::int64_t>(order.size()); ++i) {
                    auto& row = r.rows[static_cast<std::size_t>(i)];
                    row.reserve(plan.projections.size());
                    for (const auto& e : plan.projections) {
                        row.push_back(query::evaluate_row(*e, &table, ids[order[static_cast<std::size_t>(i)]]));
                    }
                }
                return;
            }
            if (plan.having) {
                std::erase_if(r.rows, [&](const auto& row) {
                    const Value keep = query::evaluate_values(*plan.having, row);
                    return keep.null || keep.i == 0;
                });
            }
            const auto order = order_rows(plan, r.rows.size(), [&](std::size_t i, std::size_t k) {
                const auto& o = plan.order_by[k];
                return o.expr ? query::evaluate_values(*o.expr, r.rows[i]) : r.rows[i][o.column];
            });
            std::vector<std::vector<Value>> rows;
            rows.reserve(order.size());
            for (const std::uint32_t i : order) {
                if (plan.projections.empty()) {
                    rows.push_back(std::move(r.rows[i]));
                    continue;
                }
                auto& row = rows.emplace_back();
                row.reserve(plan.projections.size());
                for (const auto& e : plan.projections) row.push_back(query::evaluate_values(*e, r.rows[i]));
            }
            r.rows = std::move(rows);
        }

    } // namespace

    QueryResult execute(const PhysicalPlan& plan, const storage::ColumnarTable& table, const ExecOptions& opt) {
        if (opt.vector_size == 0 || opt.vector_size > MAX_VECTOR_SIZE) {
            throw std::invalid_argument("vector size must be between 1 and " + std::to_string(MAX_VECTOR_SIZE));
        }
        if (opt.morsel_size == 0) throw std::invalid_argument("morsel size must be at least 1");

        QueryResult r;
        r.columns = plan.output;

        switch (plan.sink) {
            case SinkKind::METADATA_COUNT: {
                std::vector<Value> row;
                for (std::size_t i = 0; i < plan.aggregates.size(); ++i) {
                    row.push_back(Value::int64(static_cast<std::int64_t>(table.row_count())));
                }
                r.rows.push_back(std::move(row));
                break;
            }
            case SinkKind::ROW_IDS: {
                RowIdSink sink;
                sink.partials.resize(morsel_count(table, opt));
                run_pipeline(plan, table, opt, sink);
                std::size_t total = 0;
                for (const auto& p : sink.partials) total += p.size();
                r.row_ids.reserve(total);
                for (const auto& p : sink.partials) r.row_ids.insert(r.row_ids.end(), p.begin(), p.end());
                r.is_row_ids = true;
                break;
            }
            case SinkKind::UNGROUPED: {
                UngroupedSink sink{plan, {}};
                sink.partials.assign(morsel_count(table, opt), std::vector<AggState>(plan.aggregates.size()));
                run_pipeline(plan, table, opt, sink);
                std::vector<AggState> total(plan.aggregates.size());
                for (const auto& p : sink.partials) {
                    for (std::size_t a = 0; a < total.size(); ++a) combine(total[a], p[a]);
                }
                std::vector<Value> row;
                for (std::size_t a = 0; a < total.size(); ++a) row.push_back(finalize(plan.aggregates[a], total[a]));
                r.rows.push_back(std::move(row));
                break;
            }
            case SinkKind::GROUPED: {
                GroupedSink sink{plan, {}, opt.dense_group_keys && plan.group_keys.size() == 1};
                sink.partials.resize(morsel_count(table, opt));
                run_pipeline(plan, table, opt, sink);
                const std::size_t na = plan.aggregates.size();
                GroupIndex index;
                std::vector<GroupKey> keys;
                std::vector<AggState> states;
                for (const auto& p : sink.partials) {          // morsel order
                    for (std::size_t g = 0; g < p.keys.size(); ++g) {
                        auto [it, inserted] = index.try_emplace(p.keys[g], static_cast<std::uint32_t>(keys.size()));
                        if (inserted) {
                            keys.push_back(p.keys[g]);
                            states.resize(states.size() + na);
                        }
                        for (std::size_t a = 0; a < na; ++a) {
                            combine(states[static_cast<std::size_t>(it->second) * na + a], p.states[g * na + a]);
                        }
                    }
                }
                for (std::size_t g = 0; g < keys.size(); ++g) {
                    std::vector<Value> row;
                    for (std::size_t k = 0; k < plan.group_keys.size(); ++k) {
                        row.push_back(query::cast_value(Value::int64(keys[g][k]), plan.group_key_types[k]));
                    }
                    for (std::size_t a = 0; a < na; ++a) row.push_back(finalize(plan.aggregates[a], states[g * na + a]));
                    r.rows.push_back(std::move(row));
                }
                break;
            }
        }

        finish_result(plan, table, r);
        return r;
    }

    QueryResult run_query(const query::LogicalPlan& plan, const storage::ColumnarTable& table, const ExecOptions& options) {
        return execute(query::plan_query(plan, storage::ColumnarTable::schema()), table, options);
    }

    const Value& QueryResult::at(std::size_t row, const std::string& name) const {
        for (std::size_t c = 0; c < columns.size(); ++c) {
            if (columns[c].name == name) return rows.at(row).at(c);
        }
        throw std::out_of_range("no output column named '" + name + "'");
    }

    std::string QueryResult::to_string(std::size_t max_rows) const {
        std::ostringstream os;
        if (is_row_ids) {
            os << row_ids.size() << " matching row ids";
            if (!row_ids.empty()) {
                os << ": ";
                for (std::size_t i = 0; i < std::min(row_ids.size(), max_rows); ++i) os << (i ? ", " : "") << row_ids[i];
                if (row_ids.size() > max_rows) os << ", ...";
            }
            os << "\n";
            return os.str();
        }
        for (std::size_t c = 0; c < columns.size(); ++c) os << (c ? " | " : "") << columns[c].name;
        os << "\n";
        for (std::size_t r = 0; r < std::min(rows.size(), max_rows); ++r) {
            for (std::size_t c = 0; c < rows[r].size(); ++c) {
                os << (c ? " | " : "");
                const Value& v = rows[r][c];
                if (is_floating(v.type) && !v.null) os << std::fixed << std::setprecision(2) << v.f;
                else os << v.to_string();
            }
            os << "\n";
        }
        if (rows.size() > max_rows) os << "... (" << rows.size() << " rows)\n";
        return os.str();
    }

} // namespace pqe::execution::pipeline
