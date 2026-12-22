# Generic engine: vector-size sweep (2026-12-23)

How much does a generic, interpreted query engine cost compared with
hand-written kernels, and how does that cost depend on the vector size
(the number of rows processed per operator call)?

## Setup

| | |
|---|---|
| CPU | AMD Ryzen 7 2700 (Zen+), 8 cores / 16 threads |
| Caches | L1D 32 KiB per core, L2 512 KiB per core, L3 16 MiB (2 x 8 MiB, one per 4-core complex) |
| Memory | 16 GB |
| OS / compiler | Windows 11, MinGW GCC 16.1, `-O3 -mavx2`, Release |
| Data | TPC-H SF1 `lineitem` mapped to 7 columns (6,001,215 rows) |
| Run | `scripts/run_vector_size_sweep.py --threads 8 --repeat 9 --warmup 2`; median of 9 runs per query |
| Commit | `feature/query-layer` (M1e) |

- **Generic** = the query engine (`--engine generic`): queries are plans, run by
  the vectorized interpreter on the morsel scheduler.
- **Fused** = the hand-written OpenMP kernels (`--engine fused`), at the same
  thread count and morsel size (100,000 rows).
- Q1 (metadata COUNT) is left out. Single-key GROUP BY uses the direct-array
  path for keys in [0, 4096).

## Results

### Generic engine, 1 thread (ms)

| Vector size | Q2 | Q3 | Q4 | Q5 | Q6 | Q7 | Q8 | Q9 | Q10 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 618.56 | 443.56 | 745.21 | 505.26 | 313.04 | 660.03 | 716.86 | 646.81 | 357.93 |
| 16 | 57.10 | 47.19 | 91.95 | 68.88 | 23.57 | 63.75 | 97.25 | 52.22 | 33.84 |
| 64 | 23.61 | 26.88 | 61.67 | 31.03 | 10.04 | 26.31 | 59.36 | 24.43 | 13.54 |
| 256 | 13.93 | 20.85 | 49.55 | 19.39 | 10.44 | 18.47 | 43.23 | 16.50 | 12.18 |
| 1024 | 13.79 | 19.94 | 49.49 | 18.49 | 4.51 | 16.40 | 39.65 | 17.21 | 11.70 |
| 2048 | 12.87 | 19.24 | 50.66 | 16.97 | 9.41 | 15.72 | 39.34 | 16.29 | 11.28 |
| 4096 | 13.57 | 19.62 | 49.08 | 18.75 | 9.56 | 15.47 | 38.65 | 16.17 | 7.90 |
| 16384 | 13.09 | 17.88 | 46.63 | 17.54 | 9.27 | 15.93 | 37.97 | 16.67 | 11.11 |
| 65536 | 13.05 | 22.42 | 49.43 | 22.89 | 5.24 | 16.76 | 39.65 | 17.76 | 12.37 |

### Generic engine, 8 threads (ms)

| Vector size | Q2 | Q3 | Q4 | Q5 | Q6 | Q7 | Q8 | Q9 | Q10 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 110.32 | 112.73 | 134.44 | 102.13 | 64.00 | 119.51 | 178.87 | 133.97 | 69.78 |
| 16 | 11.87 | 9.62 | 18.70 | 13.48 | 5.65 | 12.84 | 18.73 | 11.17 | 7.61 |
| 64 | 5.51 | 5.03 | 12.72 | 6.35 | 2.40 | 5.25 | 11.78 | 5.25 | 3.12 |
| 256 | 4.02 | 3.42 | 12.04 | 4.30 | 1.48 | 3.42 | 9.80 | 3.95 | 2.00 |
| 1024 | 3.67 | 3.08 | 11.25 | 4.17 | 1.28 | 2.93 | 9.34 | 3.72 | 2.59 |
| 2048 | 3.74 | 2.97 | 11.27 | 3.92 | 1.23 | 2.83 | 9.08 | 3.54 | 1.98 |
| 4096 | 3.87 | 2.95 | 11.24 | 5.55 | 1.86 | 3.04 | 9.13 | 4.09 | 2.07 |
| 16384 | 5.01 | 3.35 | 12.04 | 11.60 | 1.28 | 3.40 | 9.08 | 8.40 | 2.24 |
| 65536 | 6.98 | 4.68 | 18.32 | 39.33 | 1.45 | 5.24 | 17.07 | 34.55 | 2.94 |

### Generic / fused latency at 8 threads

| Vector size | Q2 | Q3 | Q4 | Q5 | Q6 | Q7 | Q8 | Q9 | Q10 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32.51x | 11.71x | 27.48x | 12.77x | 21.95x | 26.93x | 14.85x | 59.44x | 32.85x |
| 16 | 1.53x | 0.61x | 3.05x | 1.20x | 1.46x | 2.79x | 1.47x | 4.48x | 3.65x |
| 64 | 1.55x | 0.51x | 2.51x | 0.79x | 0.86x | 1.29x | 0.97x | 2.00x | 1.50x |
| 256 | 1.16x | 0.36x | 2.50x | 0.55x | 0.43x | 0.85x | 0.82x | 1.55x | 0.94x |
| 1024 | 1.07x | 0.31x | 2.22x | 0.52x | 0.43x | 0.71x | 0.78x | 1.34x | 1.23x |
| 2048 | 1.07x | 0.31x | 2.28x | 0.49x | 0.44x | 0.69x | 0.73x | 1.41x | 0.94x |
| 4096 | 1.14x | 0.30x | 2.29x | 0.67x | 0.67x | 0.74x | 0.73x | 1.53x | 1.00x |
| 16384 | 1.38x | 0.34x | 2.32x | 1.45x | 0.45x | 0.85x | 0.74x | 3.32x | 1.07x |
| 65536 | 1.91x | 0.45x | 4.06x | 4.88x | 0.45x | 1.14x | 1.32x | 15.06x | 1.42x |

Repeated runs agree within a few percent at 8 threads. The 1-thread column is
noisier (Q6 measured 4.5-10.4 ms for sizes 64 and up, with no trend), so read single
cells there with care.

## What the numbers show

**1. Interpretation overhead is paid per vector, so tiny vectors are very slow.**
With 1-row vectors every row goes through the full interpreter (node
dispatch, type dispatch, selection bookkeeping, chunk setup): 12-59x slower
than the fused kernels. At 16 rows it is already 0.6-4.5x, and from 256 rows
the cost has mostly been spread over enough rows to disappear.

**2. There is a flat optimum between about 256 and 4096 rows.**
Here the generic engine runs at 0.3-2.5x the fused kernels' time. The default
of 2048 rows is in this range: an 8-byte column of 2048 values is 16 KiB, so
a few intermediate columns fit in the 32 KiB L1D.

**3. Large vectors overflow the caches, and it hurts most with 8 threads.**
Q5 and Q9 compute `Price * (1 - Discount) * Quantity`, which creates about
six intermediate FLOAT64 columns per vector:

| Vector size | Intermediates per thread | Where they live | Q9 at 8 threads |
|---:|---:|---|---:|
| 2048 | 6 x 16 KiB = 96 KiB | L2 (512 KiB) | 3.5 ms |
| 16384 | 6 x 128 KiB = 768 KiB | spills L2 into L3 | 8.4 ms |
| 65536 | 6 x 512 KiB = 3 MiB | 8 threads x 3 MiB = 24 MiB > 16 MiB L3: DRAM | 34.6 ms |

On one thread the same 3 MiB still fits in L3, so Q9 only goes from 16.3 to
17.8 ms. The slowdown at large sizes is a shared-cache capacity effect: the
working set of all threads together decides whether data stays on chip.
Queries without computed columns (Q6: one comparison, a count) barely change.

**4. A generic plan can beat the hand-written kernels.**
At 2048 rows the generic engine is faster on Q3, Q5, Q6, Q7, Q8 and Q10
(0.31-0.94x). The fused kernels first build a full row-id list for the
filter (millions of 4-byte ids written to memory and read back) and only then
aggregate. The generic pipeline filters and aggregates one vector at a time
while the vector is still in cache. That is a property of the pipeline
design (Neumann 2011; Leis et al. 2014), not of interpretation.

**5. GROUP BY is the remaining gap.**
Q4 (GROUP BY CategoryID, no filter) stays at about 2.3x the fused kernel,
which uses a direct array indexed by category. With the generic hash table
alone (`--no-dense-groups`) it was 3.6x:

| Q4, 8 threads, median of 15 | Generic, hashed | Generic, direct array | Fused |
|---|---:|---:|---:|
| T1 | 90.6 ms | 49.2 ms | (not measured here) |
| T8 | 16.2 ms | 11.0 ms | 4.6 ms |

Each generic aggregate is its own pass over the vector with a per-row group
lookup; the fused kernel updates all its accumulators in one pass.

## Limitations

- One machine, one data set (SF1), 9 fixed queries.
- The fused kernels are the project's own code, not an external baseline.
- No hardware-counter measurements yet; the cache explanation in point 3 is
  inferred from cache sizes and working-set arithmetic, not measured.
  `perf`/PAPI counters (L2/L3 misses per row) would confirm it.
