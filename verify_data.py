from data_ingestion import fetch_gfs_data
import time

print("Testing Data Ingestion...")
start = time.time()
ds = fetch_gfs_data()
if ds is not None:
    print(f"Success! Data fetched in {time.time() - start:.2f} seconds.")
    print("Variables:", list(ds.data_vars))
else:
    print("Failed to fetch data.")
