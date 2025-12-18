import metpy.calc as mpcalc
from metpy.units import units
import xarray as xr
import numpy as np
from typing import Tuple

def calculate_turbulence(ds: xr.Dataset, pressure_level: float) -> Tuple[xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray]:
    """
    Calculates Clear Air Turbulence (CAT) using the Ellrod Index (TI1).
    TI1 = VWS * Def
    
    Returns:
        ellrod_index, u, v, wind_speed
    """
    # Select level nearby and SQUEEZE to make 2D
    subset = ds.sel(isobaric=pressure_level * units.hPa, method='nearest').squeeze()
    
    u = subset['u-component_of_wind_isobaric']
    v = subset['v-component_of_wind_isobaric']
    
    # Kinematic calculations
    # Deformation (Shear + Stretching)
    deformation = mpcalc.total_deformation(u, v)
    
    # Wind Speed
    wind_speed = mpcalc.wind_speed(u, v)
    
    # Ellrod Index 1
    # Note: Typically scaling factors are applied, but raw values work for relative risk.
    ellrod_index = deformation * wind_speed 
    
    return ellrod_index, u, v, wind_speed

def calculate_icing_risk(ds: xr.Dataset, pressure_level: float) -> Tuple[xr.DataArray, np.ndarray]:
    """
    Calculates Structural Icing Potential based on Temperature and Relative Humidity.
    Criteria:
        - Temperature: 0°C to -20°C
        - Relative Humidity: > 70% (Visible moisture proxy)
    """
    subset = ds.sel(isobaric=pressure_level * units.hPa, method='nearest').squeeze()
    
    # Get values and ensure units
    t_c = subset['Temperature_isobaric'].values * units.kelvin
    t_c = t_c.to('degC').magnitude 
    
    rh = subset['Relative_humidity_isobaric'].values
    
    # Create Boolean Masks
    # 1. Temp in Icing Zone
    temp_mask = (t_c <= 0) & (t_c >= -20)
    
    # 2. High Moisture
    moisture_mask = rh > 70
    
    # Combined Risk
    icing_risk_bool = temp_mask & moisture_mask
    
    # Convert to DataArray for easy plotting with lat/lon coords
    icing_risk = xr.DataArray(icing_risk_bool, coords=subset.coords)
    
    return icing_risk, t_c

def calculate_fog_depression(ds: xr.Dataset) -> xr.DataArray:
    """
    Calculates Dewpoint Depression near surface (1000 hPa or lowest level)
    to estimate Fog Risk.
    
    Depression < 3°C typically indicates potential for fog.
    """
    try:
        # Try 1000 hPa
        subset = ds.sel(isobaric=1000 * units.hPa, method='nearest').squeeze()
    except KeyError:
        # Fallback to lowest index (usually surface/near-surface)
        subset = ds.isel(isobaric=0).squeeze()

    t_val = subset['Temperature_isobaric'].values * units.kelvin
    rh_val = subset['Relative_humidity_isobaric'].values * units.percent
    
    td_val = mpcalc.dewpoint_from_relative_humidity(t_val, rh_val)
    
    depression_quantity = t_val - td_val
    depression_c = depression_quantity.to('delta_degC').magnitude
    
    depression = xr.DataArray(depression_c, coords=subset.coords)
    return depression
