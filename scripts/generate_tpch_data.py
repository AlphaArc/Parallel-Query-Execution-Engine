import os
import sys
import time
import argparse
import duckdb

def generate_tpch_dataset(scale_factor: float, output_path: str, raw_16col: bool = False):
    print("=== TPC-H Dataset Generator ===")
    print(f"Scale Factor (SF) : {scale_factor}")
    print(f"Target Output File : {output_path}")
    print(f"Raw 16-Column Mode : {raw_16col}")

    out_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(out_dir, exist_ok=True)

    con = duckdb.connect(database=":memory:")
    
    print("\n[1/2] Invoking standard TPC-H dbgen in DuckDB...")
    t0 = time.time()
    con.execute(f"CALL dbgen(sf={scale_factor});")
    gen_time = time.time() - t0
    
    row_count = con.execute("SELECT COUNT(*) FROM lineitem").fetchone()[0]
    print(f"      Generated {row_count:,} rows in {gen_time:.2f} seconds.")

    print("\n[2/2] Exporting to CSV...")
    t0 = time.time()
    
    if raw_16col:
        con.execute(f"COPY lineitem TO '{output_path}' (HEADER, DELIMITER ',');")
    else:
        con.execute(f"""
            COPY (
                SELECT 
                    l_orderkey AS TransactionID,
                    l_partkey AS CustomerID,
                    CAST(l_quantity AS INTEGER) AS Quantity,
                    CAST(l_extendedprice AS FLOAT) AS Price,
                    CAST(l_discount AS FLOAT) AS Discount,
                    CAST(l_linenumber AS INTEGER) AS CategoryID,
                    l_shipmode AS StoreRegion
                FROM lineitem
            ) TO '{output_path}' (HEADER, DELIMITER ',');
        """)

    export_time = time.time() - t0
    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"      Export completed in {export_time:.2f} seconds.")
    print(f"      Saved file: {output_path} ({file_size_mb:.2f} MB)")
    print("\n[SUCCESS] TPC-H lineitem dataset ready for benchmarking!\n")

def main():
    parser = argparse.ArgumentParser(description="Generate official TPC-H benchmark datasets.")
    parser.add_argument("--sf", type=float, default=1.0, help="Scale factor. Default: 1.0 (~6M rows)")
    parser.add_argument("--output", type=str, default=None, help="Output CSV path.")
    parser.add_argument("--raw-16col", action="store_true", help="Export all 16 original TPC-H columns")
    args = parser.parse_args()

    if args.output is None:
        sf_str = f"{args.sf:g}".replace(".", "_")
        args.output = os.path.join("data", "tpch", f"lineitem_sf{sf_str}.csv")

    generate_tpch_dataset(args.sf, args.output, args.raw_16col)

if __name__ == "__main__":
    main()
