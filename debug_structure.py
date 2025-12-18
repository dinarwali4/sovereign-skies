from data_ingestion import fetch_gfs_data
import xarray as xr

print("Fetching data...")
ds = fetch_gfs_data()

if ds:
    print("\n--- COORDINATES ---")
    print(ds.coords)
    print("\n--- VARIABLES ---")
    print(ds.data_vars)
    print("\n--- ATTRIBUTES ---")
    print(ds.attrs)
    
    # Check for time-like coordinates
    for coord in ds.coords:
        if 'time' in coord.lower():
            print(f"\nFound time candidate: {coord}")
            print(ds[coord].values)
else:
    print("Failed to fetch data.")
