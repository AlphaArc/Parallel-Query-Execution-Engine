#include "pqe/layer1_storage/columnar_table.hpp"

#include <charconv>
#include <iostream>
#include <string_view>
#include <stdexcept>

namespace pqe::storage {

    void ColumnarTable::reserve(std::size_t capacity) {
        transaction_id_.reserve(capacity);
        customer_id_.reserve(capacity);
        quantity_.reserve(capacity);
        price_.reserve(capacity);
        discount_.reserve(capacity);
        category_id_.reserve(capacity);
        store_region_.reserve(capacity);
    }

    void ColumnarTable::clear() noexcept {
        std::vector<std::int32_t>().swap(transaction_id_);
        std::vector<std::int32_t>().swap(customer_id_);
        std::vector<std::int32_t>().swap(quantity_);
        std::vector<float>().swap(price_);
        std::vector<float>().swap(discount_);
        std::vector<std::int32_t>().swap(category_id_);
        std::vector<std::string>().swap(store_region_);
    }

    void ColumnarTable::push_back(std::int32_t tx_id, std::int32_t cust_id, std::int32_t qty,
                                  float price, float discount, std::int32_t cat_id,
                                  std::string_view region) {
        transaction_id_.push_back(tx_id);
        customer_id_.push_back(cust_id);
        quantity_.push_back(qty);
        price_.push_back(price);
        discount_.push_back(discount);
        category_id_.push_back(cat_id);
        store_region_.emplace_back(region);
    }

    const Schema& ColumnarTable::schema() {
        static const Schema s({
            {"TransactionID", LogicalType::INT32},
            {"CustomerID",    LogicalType::INT32},
            {"Quantity",      LogicalType::INT32},
            {"Price",         LogicalType::FLOAT32},
            {"Discount",      LogicalType::FLOAT32},
            {"CategoryID",    LogicalType::INT32},
        });
        return s;
    }

    namespace {
        template <class T>
        ColumnView view_of(const std::vector<T>& v) noexcept {
            return ColumnView{logical_type_of_v<T>, reinterpret_cast<const std::byte*>(v.data()), v.size()};
        }
    }

    ColumnView ColumnarTable::column(std::size_t idx) const noexcept {
        switch (idx) {
            case 0: return view_of(transaction_id_);
            case 1: return view_of(customer_id_);
            case 2: return view_of(quantity_);
            case 3: return view_of(price_);
            case 4: return view_of(discount_);
            case 5: return view_of(category_id_);
            default: return ColumnView{};
        }
    }

    SalesRecordView ColumnarTable::get_row(row_id_t row_idx) const {
        if (row_idx >= row_count()) {
            throw std::out_of_range("Row index out of range in ColumnarTable");
        }
        return SalesRecordView{
            transaction_id_[row_idx],
            customer_id_[row_idx],
            quantity_[row_idx],
            price_[row_idx],
            discount_[row_idx],
            category_id_[row_idx],
            store_region_[row_idx]
        };
    }

    std::size_t ColumnarTable::memory_usage_bytes() const noexcept {
        std::size_t total = 0;
        total += transaction_id_.capacity() * sizeof(std::int32_t);
        total += customer_id_.capacity() * sizeof(std::int32_t);
        total += quantity_.capacity() * sizeof(std::int32_t);
        total += price_.capacity() * sizeof(float);
        total += discount_.capacity() * sizeof(float);
        total += category_id_.capacity() * sizeof(std::int32_t);
        total += store_region_.capacity() * sizeof(std::string);
        for (const auto& s : store_region_) {
            total += s.capacity();
        }
        return total;
    }

    namespace {
        constexpr std::string_view kExpectedHeader =
            "TransactionID,CustomerID,Quantity,Price,Discount,CategoryID,StoreRegion";

        // Fast helper to parse integer via std::from_chars
        inline bool parse_int(const char* start, const char* end, std::int32_t& out) {
            auto [ptr, ec] = std::from_chars(start, end, out);
            return ec == std::errc() && ptr == end;
        }

        // Fast helper to parse float via std::from_chars
        inline bool parse_float(const char* start, const char* end, float& out) {
            auto [ptr, ec] = std::from_chars(start, end, out);
            return ec == std::errc() && ptr == end;
        }
    }

    bool ColumnarTable::load_from_mmap(const MmapReader& reader) {
        clear();
        if (!reader.is_open() || reader.size() == 0) {
            return false;
        }

        const char* ptr = reader.data();
        const char* end = ptr + reader.size();

        // Heuristic: ~55 bytes per CSV record for sales dataset
        const std::size_t estimated_rows = reader.size() / 55 + 1000;
        reserve(estimated_rows);

        // Validate the header: the parser maps fields by position, so a file
        // with a different layout (e.g. the raw 16-column TPC-H lineitem
        // export) would otherwise load "successfully" with every column wrong.
        const char* header_start = ptr;
        while (ptr < end && *ptr != '\n') {
            ++ptr;
        }
        std::string_view header(header_start, static_cast<std::size_t>(ptr - header_start));
        if (!header.empty() && header.back() == '\r') {
            header.remove_suffix(1);
        }
        if (header.size() >= 3 && header.substr(0, 3) == "\xEF\xBB\xBF") {
            header.remove_prefix(3); // UTF-8 byte-order mark
        }
        if (header != kExpectedHeader) {
            std::cerr << "[ERROR] Unexpected CSV header.\n"
                      << "  expected: " << kExpectedHeader << "\n"
                      << "  found:    " << header << "\n";
            return false;
        }
        if (ptr < end && *ptr == '\n') {
            ++ptr;
        }

        std::size_t line_number = 1;
        std::size_t rejected = 0;

        // Fast zero-copy line and token scanning
        while (ptr < end) {
            if (*ptr == '\r' || *ptr == '\n') {
                ++ptr;
                continue;
            }

            const char* line_start = ptr;
            ++line_number;
            while (ptr < end && *ptr != '\n') {
                ++ptr;
            }
            const char* line_end = ptr;
            if (line_end > line_start && *(line_end - 1) == '\r') {
                --line_end;
            }
            if (ptr < end) {
                ++ptr; // Move past '\n'
            }

            // Parse 7 comma-separated fields:
            // TransactionID,CustomerID,Quantity,Price,Discount,CategoryID,StoreRegion
            const char* cursor = line_start;
            const char* token_start = cursor;
            int field_index = 0;

            std::int32_t tx_id = 0;
            std::int32_t cust_id = 0;
            std::int32_t qty = 0;
            float price = 0.0f;
            float discount = 0.0f;
            std::int32_t cat_id = 0;
            std::string_view region{};
            bool ok = true;

            while (cursor <= line_end) {
                if (cursor == line_end || *cursor == ',') {
                    switch (field_index) {
                        case 0: ok &= parse_int(token_start, cursor, tx_id); break;
                        case 1: ok &= parse_int(token_start, cursor, cust_id); break;
                        case 2: ok &= parse_int(token_start, cursor, qty); break;
                        case 3: ok &= parse_float(token_start, cursor, price); break;
                        case 4: ok &= parse_float(token_start, cursor, discount); break;
                        case 5: ok &= parse_int(token_start, cursor, cat_id); break;
                        case 6: region = std::string_view(token_start, static_cast<std::size_t>(cursor - token_start)); break;
                        default: break;
                    }
                    ++field_index;
                    token_start = cursor + 1;
                }
                ++cursor;
            }

            if (ok && field_index == 7) {
                push_back(tx_id, cust_id, qty, price, discount, cat_id, region);
            } else {
                if (rejected < 5) {
                    std::cerr << "[ERROR] Malformed CSV row at line " << line_number << ": "
                              << std::string_view(line_start, static_cast<std::size_t>(line_end - line_start)) << "\n";
                }
                ++rejected;
            }
        }

        if (rejected > 0) {
            std::cerr << "[ERROR] " << rejected << " malformed row(s) rejected; refusing to run on partial data.\n";
            return false;
        }
        return true;
    }

} // namespace pqe::storage
