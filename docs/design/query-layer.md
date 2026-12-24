# Design: Expression and Query Plan Layer (Layer 2)

Status: **Milestones 1 and 2 implemented** (M1a-M1e, M2)

Changes from the draft, made during implementation:
- The `--fast-paths` switch was dropped: `--engine fused|generic|both` already
  gives the generic vs hand-written comparison without mixing the two.
- No separate `Project` node in M1: aggregates take expressions directly.
  Output projection arrives with SQL `SELECT` lists in M2.
- `GROUP BY` uses a flat open-addressing table (std::unordered_map was 2-3x
  slower) plus the direct-array path for single keys in [0, 4096),
  switchable with `--no-dense-groups`.
- First results: [`docs/results/2026-12-23-vector-size-sweep.md`](../results/2026-12-23-vector-size-sweep.md).

Changes made in Milestone 2 (SQL):
- `LogicalPlan` gained a SELECT list, HAVING and ORDER BY expressions. They run
  row by row on the finished result, after HAVING, ORDER BY and LIMIT, so a
  plain `SELECT` reads its columns only for the rows it returns.
- The parser replaces aggregates and GROUP BY expressions with references to
  the aggregation output by position (`#0`, `#1`, ... in `--explain`).
- `Value` can be NULL. The only source is an aggregate over zero rows, which
  M1 reported as 0.
- Aggregate inputs are deduplicated by structure. M1 compared their printed
  text, which rounds literals, so `SUM(x * 1.0000001)` and
  `SUM(x * 1.0000002)` returned the same number.

## 1. Why

Today every query is a hand-written C++ function (`filter_quantity_and_category`,
`aggregate_price`, `group_by_category`, ...). Adding a query means writing a new
kernel, and the engine cannot answer anything it was not compiled for.

This layer lets a query be *described* as data (expressions plus plan nodes) and
executed by one generic, parallel, vectorized runtime. The existing kernels stay
as test oracles and as optional fast paths.

The repo already names layers 1, 3, 4 and 5; layer 2 (planning) was never built.
This fills that gap.

## 2. Goals and non-goals

**Milestone 1 goals**
- Express Q1–Q10 through a C++ builder API, with no per-query kernel code.
- Results identical to the existing operators (the correctness test proves it).
- Same parallel model as now: morsels handed to OpenMP threads.
- A benchmark mode that compares *generic* and *hand-fused* execution per query,
  plus a vector-size sweep (the main COA experiment of this milestone).
- No new third-party dependencies; C++20 only.

**Not in Milestone 1** (planned later, see section 10)
- SQL text parsing (M2), arbitrary CSV schemas and strings (M3), joins (M4).
- NULL values. The data has none; validity bitmaps can be added later.
- A cost-based optimizer. Only a few fixed rewrite rules (section 7).

## 3. Overview

```
 QueryBuilder (C++ API)      later: SQL parser (M2)
            \                  /
             v                v
        LogicalPlan  (unbound: column names, untyped expressions)
             |
          Binder      resolve names -> column indices, check types, insert casts
             |
        Planner       rewrite rules, choose fast paths, split into pipelines
             |
       PhysicalPlan   Pipeline = Source -> [Operators...] -> Sink
             |
     PipelineExecutor  OpenMP threads pull morsels; each morsel is processed
                       in vectors of N rows (default 2048); thread-local sink
                       state is combined at the end
             |
        QueryResult   typed columns + schema, printable, comparable
```

New code lives in `include/pqe/layer2_planner/` and `src/layer2_planner/`
(expressions, binder, plans, planner) and `layer3_execution/pipeline/`
(vectors, executor, generic operators). Existing files only gain additions.

## 4. Storage changes (small, no behaviour change)

`ColumnarTable` gets a schema and generic column access next to the existing
typed accessors:

```cpp
enum class LogicalType : std::uint8_t { INT32, INT64, FLOAT32, FLOAT64, BOOL };

struct ColumnInfo { std::string name; LogicalType type; };

class ColumnarTable {
public:
    const Schema& schema() const noexcept;                 // 6 numeric columns in M1
    std::optional<std::size_t> column_index(std::string_view name) const;
    ColumnView column(std::size_t idx) const noexcept;      // {type, const void* data, size}
    // existing accessors (prices(), quantities(), ...) unchanged
};
```

`StoreRegion` (strings) is left out of the generic schema in M1 because no query
uses it; M3 adds dictionary-encoded strings.

## 5. Vectors and chunks

A morsel (default 100,000 rows) is too large to keep intermediate results in
cache. Inside a morsel, the pipeline processes **vectors** of `N` rows.

```cpp
struct Vector {            // one column of up to N values
    LogicalType type;
    const void* data;      // points into the table (zero-copy) or into owned buffer
    std::unique_ptr<std::byte[]> owned;   // only for computed columns
};

struct DataChunk {
    std::size_t count;                  // physical rows in this vector, <= N
    row_id_t base_row;                  // first table row (for row ids)
    std::vector<Vector> columns;
    SelectionVector sel;                // active rows; empty = all `count` rows
};
```

- Default `N = 2048`: 2048 x 4 B = 8 KiB per column, so a few columns plus the
  selection vector stay in a typical 32–48 KiB L1D cache.
- `N` is a runtime flag (`--vector-size`) so it can be swept.
- Scanned columns are zero-copy pointers into the table; only computed
  expressions (e.g. `price * (1 - discount)`) write into a per-thread buffer that
  is reused for every vector.
- Selection vectors use `uint16_t` indices (relative to the vector), half the
  memory traffic of `uint32_t`; requires `N <= 65536`.

## 6. Expressions

### 6.1 Building

```cpp
using namespace pqe::expr;
auto pred = col("Quantity") > lit(25) && col("CategoryID") == lit(2);
auto net  = col("Price") * (lit(1.0) - col("Discount")) * col("Quantity");
```

Node kinds: `ColumnRef`, `Literal`, `Compare{EQ,NE,LT,LE,GT,GE}`,
`And`, `Or`, `Not`, `Arith{ADD,SUB,MUL,DIV}`, `Cast`.
Expressions are immutable trees held by `std::shared_ptr<const Expr>`.

### 6.2 Binding

The binder walks the tree once per query:
- resolves `ColumnRef` names to column indices (error message lists valid names);
- computes each node's result type with simple promotion rules
  (`INT32 op FLOAT32 -> FLOAT64`, comparisons -> `BOOL`);
- inserts explicit `Cast` nodes, so evaluation never decides types per row;
- rejects bad queries early (`Price AND 3`, unknown column, divide by literal 0).

Arithmetic over floats is done in `FLOAT64`, matching the precision fix on the
current branch (float accumulation drifted by up to ~4M on SUMs of ~1.28e12).

### 6.3 Evaluation: a vectorized interpreter

Two entry points per bound expression:

```cpp
// Compute a value column for the active rows of a chunk.
void evaluate(const BoundExpr&, const DataChunk&, Vector& out, ThreadScratch&);

// Narrow the chunk's selection to rows where the predicate is true.
void select(const BoundExpr&, DataChunk&, ThreadScratch&);
```

- The interpreter dispatches **once per vector**, not once per row. The inner
  loops are templates over type and operator
  (`template<class T, class Op> void cmp_col_const(...)`), so the compiler can
  auto-vectorize them, and the per-vector dispatch cost is spread over N rows.
  This is the MonetDB/X100 idea, and section 9 measures it.
- `AND` narrows the selection conjunct by conjunct, so later conjuncts only
  look at surviving rows. `OR` evaluates both sides and merges selections.
- Specialized kernels for the common shapes: column vs constant, and dense
  selection (no selection vector yet).
- No `std::function` and no virtual calls in inner loops.

## 7. Plans

### 7.1 Logical plan

```cpp
auto q = QueryBuilder(table)
            .filter(col("Quantity") > lit(25))
            .group_by({col("CategoryID")})
            .aggregate({count_star(), sum(col("Quantity")), avg(col("Price")),
                        min(col("Price")), max(col("Price"))})
            .order_by({asc(col("CategoryID"))})
            .build();
```

Logical nodes: `Scan`, `Filter`, `Project`, `Aggregate(groups, aggs)`,
`OrderBy`, `Limit`. The M2 SQL parser will produce the same nodes.

### 7.2 Planner rules (fixed, no cost model)

1. **Column pruning:** the scan reads only columns that some expression uses.
2. **Metadata COUNT:** `COUNT(*)` with no filter returns `row_count()` (Q1);
   reported as such, as the current CLI already does.
3. **Fast paths (switchable):** if a pipeline matches an existing hand-fused
   kernel exactly, the planner may call that kernel. Off by default in the
   comparison benchmark so the generic numbers are honest
   (`--fast-paths=on|off`).
4. **Pipeline split:** `Aggregate` and `OrderBy` are pipeline breakers.

### 7.3 Physical operators and the executor

A pipeline is `TableScan -> (Filter | Project)* -> Sink`.

```cpp
struct Sink {
    virtual std::unique_ptr<LocalState>  make_local() const = 0;
    virtual void sink(DataChunk&, LocalState&) const = 0;     // per vector
    virtual void combine(std::span<LocalState*> locals_in_morsel_order) = 0;
    virtual QueryResult finalize() = 0;
};
```

Sinks in M1:
- `UngroupedAggregateSink` with `COUNT(*)`, `COUNT`, `SUM`, `MIN`, `MAX`, `AVG`.
  Integer sums use `int64`, float sums `double`.
- `HashAggregateSink` with one or more `INT32` keys. Each thread has its own
  hash table, merged at the end (same idea as `OmpGroupBy`). If the binder
  knows the key range is small (CategoryID 1–7), a dense array replaces the
  hash table; this is another measurable choice.
- `MaterializeSink` (row ids or projected columns, in morsel order), used for
  plain filters and as input to `OrderBy`/`Limit`, which then run on one
  thread because results are small.

**Determinism.** Floating-point sums depend on the order of addition. Partial
aggregates are kept per morsel and combined in morsel-id order, the same
approach used to fix the filter's row order. So results are bit-identical
across runs and thread counts.

**Executor.** One `#pragma omp parallel` region per pipeline. Threads pull
morsels with `schedule(dynamic, 1)` over morsel ids (or the existing
`MorselAllocator`), cut each morsel into vectors, and push them through the
operators. Same morsel size flag as today.

## 8. Testing

- **Equivalence:** Q1–Q10 written with the builder must equal the existing
  operators' results, at 1/4/8 threads and morsel sizes 3, 4096, 777777,
  on the 1M-row synthetic table plus the 13-row and empty tables already in
  `tests/correctness_test.cpp`.
- **Expression unit tests:** every operator and type combination against a
  slow scalar reference evaluator; edge cases (empty selection, all rows
  pass, vector size 1, `N` not dividing the morsel size).
- **Random expressions:** generate a few thousand random predicates and
  arithmetic trees over the 6 columns, compare vectorized vs scalar reference.
  (In M2 the same idea becomes differential testing against DuckDB.)
- **Binder errors:** unknown column, type mismatch, all produce clear messages.
- CI unchanged: the new tests run under `ctest` on all four platforms.

## 9. The experiment this enables

For each query, at 1/2/4/8 threads, median of N runs:

| Measurement | Question |
|---|---|
| generic vs hand-fused time | What does generality cost? |
| vector size 256 ... 65536 | Where does the cost bottom out, and does it rise again when vectors overflow L1/L2? |
| with/without `uint16` selection | How much does selection-vector width matter? |
| dense array vs hash table GROUP BY | Effect of the data structure on cache misses. |

The expected result is that interpretation overhead is large at small vector
sizes, mostly disappears near L1-sized vectors, and rises again past L2. That
curve, explained with cache sizes, is a COA result in its own right.
Hardware counters (section 5 of the improvement list) can confirm it later.

CLI additions: `--engine=fused|generic|both`, `--vector-size N`,
`--fast-paths=on|off`. Existing output lines stay unchanged so the scripts keep
working; generic results get their own clearly labelled lines.

## 10. Milestones

Each step is its own commit (or small PR) with tests passing.

| Step | Content | Done when |
|---|---|---|
| M1a | `LogicalType`, `Schema`, `ColumnView`, `Vector`, `DataChunk` | Builds, existing tests pass |
| M1b | Expressions, binder, vectorized `evaluate`/`select`, scalar reference | Expression and random tests pass |
| M1c | Pipeline executor, `UngroupedAggregateSink`, `MaterializeSink` | Q1–Q3, Q5–Q7, Q9, Q10 match the existing operators |
| M1d | `HashAggregateSink` (+ dense path), `OrderBy`, `Limit` | Q4 and Q8 match |
| M1e | `--engine`, `--vector-size`, `--fast-paths`; sweep in scripts; README | Benchmark table from section 9 produced |
| M2 | SQL subset parser -> logical plan; DuckDB differential fuzzing script | Random SQL queries agree with DuckDB |
| M3 | Schema from CSV header, type inference, dictionary strings | Full 16-column TPC-H `lineitem`, official Q1 and Q6 |
| M4 | Parallel hash join (then radix-partitioned) | TPC-H Q3, Q5, Q10 |

## 11. Decisions to confirm

1. **Builder API first, SQL in M2.** Keeps M1 about execution, not parsing.
2. **Write the SQL parser ourselves in M2** (small recursive-descent grammar)
   rather than adding a parser library. More to show, no dependency.
3. **Default vector size 2048**, tunable.
4. **No NULLs in M1.**
5. **Merge `fix/code-review-2026-12` into `main` first**, then rebase this
   branch, so the new work starts from the corrected engine.

## 12. Risks

- *Generic path much slower than fused kernels.* That is a result, not a
  failure; the fast-path switch keeps the old numbers available.
- *Template growth slows compiles.* Limit instantiations to the 5 types and
  the operators actually used; keep kernels in one translation unit.
- *Determinism costs memory* (per-morsel partials). Partials are small
  (one aggregate state per morsel); for GROUP BY, per-morsel hash tables
  are merged per thread first if this becomes a problem.
