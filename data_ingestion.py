
import xarray as xr
from siphon.catalog import TDSCatalog
from datetime import datetime, timedelta
import pandas as pd
import streamlit as st
import metpy.calc as mpcalc
from metpy.units import units
from typing import Optional, Dict
from tenacity import retry, stop_after_attempt, wait_exponential
import ssl
import sys

# ------------------------------------------------------------------
# SSL CONFIGURATION (MacOS Fix)
# ------------------------------------------------------------------
# Fixes "certificate verify failed" error on macOS if root certs aren't installed
if sys.platform == 'darwin':
    try:
        _create_unverified_https_context = ssl._create_unverified_context
    except AttributeError:
        pass
    else:
        ssl._create_default_https_context = _create_unverified_https_context

# ------------------------------------------------------------------
# CONSTANTS
# ------------------------------------------------------------------
# Bounding Box for Pakistan (approximate)
# Page 2: "From the Arabian Sea to the roof of the world"
PAK_REGION = {
    'north': 37.5,
    'south': 23.0,
    'west': 60.0,
    'east': 78.0
}

# ------------------------------------------------------------------
# DATA FUNCTIONS
# ------------------------------------------------------------------
@st.cache_resource(ttl=3600, show_spinner=False)
def fetch_gfs_data() -> Optional[xr.Dataset]:
    """
    Connects to NOAA GFS via THREDDS (NCSS) to get real-time forecast data.
    Returns an xarray Dataset or None if connection fails.
    """
    # URL for the GFS 0.25 Degree Forecast (Global)
    cat_url = 'https://thredds.ucar.edu/thredds/catalog/grib/NCEP/GFS/Global_0p25deg/catalog.xml'
    
    try:
        # Retry logic wrapper internally if needed, or we just rely on the user re-running. 
        # But let's wrap the core logic for robustness
        return _fetch_with_retry(cat_url)
        
    except Exception as e:
        # Log error but let the UI handle the display
        st.error(f"Error fetching GFS Data: {e}")
        return None

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
def _fetch_with_retry(cat_url):
    cat = TDSCatalog(cat_url)
    # Get the latest available run
    latest_ds = cat.datasets[-1]
    ncss = latest_ds.subset()
    
    query = ncss.query()
    query.lonlat_box(north=PAK_REGION['north'], 
                        south=PAK_REGION['south'], 
                        east=PAK_REGION['east'], 
                        west=PAK_REGION['west'])
    
    # SIMULATION UPDATE: Fetch Time Series (Next 12-24 hours)
    # Get current time and +24 hours
    now = datetime.utcnow()
    end = now + pd.Timedelta(hours=24)
    query.time_range(now, end)
    query.accept('netcdf4')
    
    # Variables for aviation hazards
    # u-component, v-component of wind, Temperature, Relative Humidity, Geopotential Height
    query.variables('u-component_of_wind_isobaric', 
                    'v-component_of_wind_isobaric',
                    'Temperature_isobaric',
                    'Relative_humidity_isobaric',
                    'Geopotential_height_isobaric')
    
    # Fetch data
    data = ncss.get_data(query)
    ds = xr.open_dataset(xr.backends.NetCDF4DataStore(data))
    
    # Parse with MetPy to identify coordinates (pressure, lat, lon)
    ds = ds.metpy.parse_cf()
    return ds