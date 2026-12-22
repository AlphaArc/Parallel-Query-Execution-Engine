#pragma once

// The ten benchmark queries (Q1-Q10) written as query-builder plans, so the
// generic engine can run them and be compared with the hand-fused kernels.

#include "pqe/layer2_planner/logical_plan.hpp"

#include <string>
#include <vector>

namespace pqe::query {

    struct NamedQuery {
        std::string id;      // "Q1" ... "Q10"
        std::string label;   // same wording as the benchmark output
        LogicalPlan plan;
    };

    [[nodiscard]] inline std::vector<AggSpec> price_stats() {
        return {count_star(), sum(col("Price")), avg(col("Price")), min(col("Price")), max(col("Price"))};
    }

    [[nodiscard]] inline E net_sales() { return col("Price") * (1.0 - col("Discount")) * col("Quantity"); }

    [[nodiscard]] inline std::vector<AggSpec> category_stats() {
        return {count_star(), sum(col("Quantity")), sum(col("Price")), min(col("Price")), max(col("Price")), avg(col("Price"))};
    }

    [[nodiscard]] inline std::vector<NamedQuery> benchmark_queries() {
        std::vector<NamedQuery> q;
        q.push_back({"Q1", "COUNT(*) (row-count metadata, no scan)",
                     QueryBuilder().aggregate({count_star()}).build()});
        q.push_back({"Q2", "Filter (Quantity > 25 AND CategoryID == 2)",
                     QueryBuilder().filter(col("Quantity") > 25 && col("CategoryID") == 2).build()});
        q.push_back({"Q3", "Filter (Quantity > 25) + Aggregate Price",
                     QueryBuilder().filter(col("Quantity") > 25).aggregate(price_stats()).build()});
        q.push_back({"Q4", "GROUP BY CategoryID",
                     QueryBuilder().group_by({col("CategoryID")}).aggregate(category_stats())
                         .order_by({asc("CategoryID")}).build()});
        q.push_back({"Q5", "Filter (CategoryID == 1) + Aggregate Net Sales",
                     QueryBuilder().filter(col("CategoryID") == 1)
                         .aggregate({count_star(), sum(net_sales()).as("net_sales")}).build()});
        q.push_back({"Q6", "Filter (Quantity > 45) + COUNT(*)",
                     QueryBuilder().filter(col("Quantity") > 45).aggregate({count_star()}).build()});
        q.push_back({"Q7", "Filter (Quantity > 20 AND CategoryID == 5) + Aggregate Price",
                     QueryBuilder().filter(col("Quantity") > 20 && col("CategoryID") == 5).aggregate(price_stats()).build()});
        q.push_back({"Q8", "Filter (Quantity > 25) + GROUP BY CategoryID",
                     QueryBuilder().filter(col("Quantity") > 25).group_by({col("CategoryID")})
                         .aggregate(category_stats()).order_by({asc("CategoryID")}).build()});
        q.push_back({"Q9", "Full Table Aggregate (Net Sales)",
                     QueryBuilder().aggregate({sum(net_sales()).as("net_sales")}).build()});
        q.push_back({"Q10", "Filter (CategoryID == 4) + Aggregate Quantity",
                     QueryBuilder().filter(col("CategoryID") == 4).aggregate({sum(col("Quantity"))}).build()});
        return q;
    }

} // namespace pqe::query
