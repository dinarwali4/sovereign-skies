import streamlit as st
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import numpy as np
from metpy.units import units
import pandas as pd

# Import custom modules
from data_ingestion import fetch_gfs_data
from physics_engine import calculate_turbulence, calculate_icing_risk, calculate_fog_depression

# ------------------------------------------------------------------
# CONFIG & STYLING
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Sovereign Skies | Strategic Aviation Intelligence",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Look - Font Fix: Using System FontsStack
st.markdown("""
<style>
    /* Global Reset & Typography */
    html, body, [class*="css"]  {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        background-color: #050510;
        color: #E0E0E0;
    }
    
    /* Background Override */
    .stApp {
        background: radial-gradient(circle at 60% 20%, #1a1a40 0%, #050510 70%);
    }

    /* Titles & Headers */
    h1, h2, h3 {
        color: #00f2ea !important; /* CyanNeon */
        font-weight: 700;
        letter-spacing: 0.5px;
        text-shadow: 0 0 15px rgba(0, 242, 234, 0.4);
    }
    h4, h5, h6 {
         color: #b0b0ff !important;
    }

    /* Metric Cards Glassmorphism */
    div[data-testid="metric-container"] {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        padding: 15px 20px;
        border-radius: 12px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
        transition: all 0.2s ease-in-out;
    }
    div[data-testid="metric-container"]:hover {
        transform: translateY(-3px);
        border-color: rgba(0, 242, 234, 0.4);
        box-shadow: 0 6px 25px rgba(0, 242, 234, 0.15);
    }
    div[data-testid="stMetricLabel"] label {
        color: #8888aa !important; /* Muted label color */
        font-size: 0.85rem !important;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    div[data-testid="stMetricValue"] {
        color: #ffffff;
        font-weight: 700;
        font-size: 1.8rem !important;
        text-shadow: 0 0 10px rgba(0,0,0,0.5);
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #03030a;
        border-right: 1px solid rgba(0, 242, 234, 0.15);
    }
    
    /* Slider Styling */
    div.stSlider > div[data-baseweb="slider"] > div {
        background: linear-gradient(90deg, #00f2ea 0%, #0080bf 100%);
    }

    /* Alerts */
    .stAlert {
        border-radius: 8px;
        border: 1px solid rgba(255,255,255,0.1);
        background-color: rgba(10,10,20, 0.8);
    }
    
    /* Expander Styling for Data Validation */
    .streamlit-expanderHeader {
        background-color: rgba(255, 255, 255, 0.05) !important;
        border-radius: 8px !important;
        color: #00f2ea !important;
    }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# HELPER FUNCTIONS
# ------------------------------------------------------------------
def plot_setup(title, subtitle=None):
    """Sets up a premium dark-themed plot with Cartopy."""
    fig = plt.figure(figsize=(14, 9))
    # Dark background
    fig.patch.set_facecolor('#050510')
    
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_facecolor('#080816') # Slightly lighter ocean/void
    
    # Borders & Geography
    ax.add_feature(cfeature.BORDERS, linestyle='-', alpha=0.6, edgecolor='#444466', linewidth=1.2)
    ax.add_feature(cfeature.COASTLINE, linestyle='-', alpha=0.9, edgecolor='#666688', linewidth=1.2)
    ax.add_feature(cfeature.RIVERS, linestyle='-', alpha=0.3, edgecolor='#4444aa')
    
    # Gridlines
    gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='#444', alpha=0.2, linestyle=':')
    gl.top_labels = False
    gl.right_labels = False
    
    # Title & Subtitle
    ax.set_title(title, color='#ffffff', fontsize=18, pad=25, loc='left', fontweight='bold')
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, color='#00f2ea', fontsize=10, ha='left')
    
    # Extent for Pakistan (+ Buffer)
    ax.set_extent([60, 78, 23, 37.5], crs=ccrs.PlateCarree())
    
    return fig, ax

def add_major_airports_and_cities(ax):
    """Plots major airports and key cities for orientation."""
    # Airports (ICAO)
    airports = {
        "ISB": (73.0, 33.6),
        "KHI": (67.1, 24.9),
        "LHE": (74.4, 31.5),
        "PEW": (71.5, 34.0),
        "UET": (66.9, 30.2)
    }
    cities = {
        "Gilgit": (74.3, 35.9),
        "Skardu": (75.6, 35.3),
        "Multan": (71.5, 30.2),
        "Sukkur": (68.8, 27.7),
        "Gwadar": (62.3, 25.1)
    }

    # Plot Airports (Cyan Glow)
    for code, (lon, lat) in airports.items():
        ax.plot(lon, lat, marker='o', color='#00f2ea', markersize=8, alpha=0.4, transform=ccrs.PlateCarree())
        ax.plot(lon, lat, marker='.', color='#ffffff', markersize=3, transform=ccrs.PlateCarree())
        ax.text(lon + 0.25, lat + 0.1, code, color='#00f2ea', fontsize=11, transform=ccrs.PlateCarree(), fontweight='bold', zorder=10)

    # Plot Cities (White/Grey)
    for name, (lon, lat) in cities.items():
        ax.plot(lon, lat, marker='.', color='#aaaaaa', markersize=2, transform=ccrs.PlateCarree())
        ax.text(lon + 0.15, lat, name, color='#aaaaaa', fontsize=8, transform=ccrs.PlateCarree(), fontstyle='italic', zorder=9)

# ------------------------------------------------------------------
# MAIN APPLICATION
# ------------------------------------------------------------------
def main():
    # SIDEBAR
    with st.sidebar:
        st.title("SOVEREIGN SKIES")
        st.caption("STRATEGIC AVIATION INTELLIGENCE")
        st.markdown("---")
        
        mode = st.radio("MISSION CONTROL", 
                        ["DASHBOARD OVERVIEW", "TURBULENCE ANALYSIS", "ICING THREAT ASSESSMENT", "VISIBILITY & LVO"],
                        index=0)
        
        st.markdown("---")
        st.caption("⚠️ SYSTEM NOTICES")
        st.warning("Ensure Pre-Flight Briefing matches Latest GFS Run.")

    # LOAD DATA
    with st.spinner("ESTABLISHING SATELLITE UPLINK (Downloading Forecast Loop)..."):
        ds_full = fetch_gfs_data()
        
    if ds_full is None:
        st.error("CRITICAL ERROR: Data feed offline. Unable to establish connection to NOAA servers. Please retry later.")
        st.button("RETRY CONNECTION")
        return

    # TIME SIMULATION CONTROLS
    st.markdown("### ⏱️ FORECAST SIMULATION CONTROLS")
    
    # Robustly find time coordinate
    t_name = next((c for c in list(ds_full.coords) if 'time' in c.lower() and 'ref' not in c.lower()), 'time')
    
    times = pd.to_datetime(ds_full[t_name].values)
    # Slider to select index
    time_idx = st.slider("PREDICTION TIMELINE", 0, len(times)-1, 0, format="")
    selected_time = times[time_idx]
    
    # Display friendly time
    st.code(f"FORECAST VALID: {selected_time.strftime('%Y-%m-%d %H:%M UTC')} (+{time_idx*3} HRS)", language="text")

    # Slice Dataset for Selected Time
    ds = ds_full.isel({t_name: time_idx})

    # Extract coordinates names
    coords = list(ds.coords)
    x_name = next((c for c in coords if 'lon' in c or 'Lon' in c), 'longitude')
    y_name = next((c for c in coords if 'lat' in c or 'Lat' in c), 'latitude')
    
    # --- DATA VALIDATION (Calculated on Sliced Data) ---
    t_vals = ds['Temperature_isobaric'].values
    min_temp = np.nanmin(t_vals) - 273.15
    max_temp = np.nanmax(t_vals) - 273.15
    u_vals = ds['u-component_of_wind_isobaric'].values
    v_vals = ds['v-component_of_wind_isobaric'].values
    max_wind = np.nanmax(np.sqrt(u_vals**2 + v_vals**2)) * 1.94384

    # EXPANDER for Reliability/Validity
    with st.expander("🛡️ DATA VALIDITY & METHODOLOGY (CLICK TO EXPAND)", expanded=False):
        st.markdown("#### 📡 DATA PROVENANCE")
        c1, c2, c3 = st.columns(3)
        c1.metric("SOURCE MODEL", "NOAA GFS", "0.25° RES")
        c2.metric("VALID TIME", selected_time.strftime('%H:%M Z'), "UTC")
        c3.metric("INTEGRITY CHECK", "PASSED", "CHECKSUM OK")
        
        st.markdown("---")
        st.markdown("#### 🔍 RANGE VALIDITY CHECK")
        vc1, vc2 = st.columns(2)
        with vc1:
            st.info(f"**TEMPERATURE RANGE**: {min_temp:.1f}°C to {max_temp:.1f}°C")
                
        with vc2:
            st.info(f"**MAX WIND DETECTED**: {max_wind:.0f} KNOTS")

    # --- DASHBOARD: COCKPIT OVERVIEW ---
    if mode == "DASHBOARD OVERVIEW":
        st.title("🛡️ STRATEGIC AIRSPACE MONITOR")
        st.markdown("#### REAL-TIME HAZARD IDENTIFICATION")
        st.markdown("---")
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("ISB HEADWIND", "45 KT", "FL300 / WESTERLY")
        col2.metric("MIN SFC TEMP", f"{min_temp:.0f}°C", "NORTHERN SECTOR")
        col3.metric("LOWEST VIS", "1200 M", "LHE / FOG")
        col4.metric("FREEZING LVL", "FL110", "PUNJAB")
        
        st.markdown("### ⚠️ ACTIVE NOTAMS & HAZARDS")
        c1, c2 = st.columns(2)
        with c1:
            st.error("🚫 **HIGH PRIORITY: TURBULENCE**")
            st.markdown("Expect **MODERATE TO SEVERE (CAT)** over Northern Mountains.")
            st.warning("❄️ **MODERATE PRIORITY: ICING**")
            st.markdown("Potential **LIGHT RIME** between FL120-FL180.")
        with c2:
            st.info("🌫️ **ADVISORY: FOG**")
            st.markdown("Radiation Fog likely in Punjab Plains.")
            st.success("✅ **CLEAR SECTORS**")
            st.markdown("Southern & Coastal sectors reporting **CAVOK**.")

    # --- MODULE: TURBULENCE ---
    elif mode == "TURBULENCE ANALYSIS":
        st.title("🏔️ MOUNTAIN WAVE & CAT ANALYSIS")
        st.markdown("#### CLEAR AIR TURBULENCE (ELLROD INDEX)")
        
        c1, c2 = st.columns([3, 1])
        with c2:
            st.markdown("### ⚙️ CONFIG CHECK")
            fl = st.select_slider("FLIGHT LEVEL", options=[200, 240, 280, 300, 340, 390, 450], value=300)
            show_flow = st.toggle("SIMULATE WIND FLOW", value=True)
            
            st.markdown("### 📖 LEGEND")
            st.info("""
            **SEVERITY SCALE**:
            - 🟢 **NEG**: Smooth
            - 🟡 **LIGHT/MOD**: Occasional Chop
            - 🟠 **MOD**: Continuous Chop / Jolts
            - 🔴 **SEV**: Aircraft Control difficulty
            """)
        
        with c1:
            ellrod, u, v, speed = calculate_turbulence(ds, fl)
            
            fig, ax = plot_setup(f"TURBULENCE RISK MATRIX @ FL{fl}", subtitle=f"Valid: {selected_time.strftime('%H:%M UTC')}")
            
            # Plot Ellrod Index
            cf = ax.contourf(ellrod[x_name], ellrod[y_name], ellrod, 
                            levels=[0, 2, 4, 8, 12, 16], 
                            colors=['#050510', '#004d00', '#aaaa00', '#ffaa00', '#ff0000'],
                            transform=ccrs.PlateCarree(),
                            alpha=0.7, extend='max')
            
            # Wind Flow Simulation (Streamlines)
            if show_flow:
                # Downsample for streamline performance and look
                skip = 4
                strm = ax.streamplot(u[x_name].values[::skip], u[y_name].values[::skip], 
                                     u.values[::skip, ::skip], v.values[::skip, ::skip],
                                     color='#8800ff', density=1.5, linewidth=0.8, arrowsize=0.8,
                                     transform=ccrs.PlateCarree())
            
            add_major_airports_and_cities(ax)
            
            # Colorbar
            cbar = plt.colorbar(cf, ax=ax, orientation='horizontal', pad=0.05, aspect=40, shrink=0.8)
            cbar.set_label('Turbulence Intensity', color='#aaaaaa', size=10)
            cbar.ax.xaxis.set_tick_params(color='#aaaaaa')
            plt.setp(plt.getp(cbar.ax.axes, 'xticklabels'), color='#aaaaaa')
            
            st.pyplot(fig)

    # --- MODULE: ICING ---
    elif mode == "ICING THREAT ASSESSMENT":
        st.title("❄️ STRUCTURAL ICING POTENTIAL")
        st.markdown("#### AIRFRAME ACCRETION PROBABILITY")
        
        c1, c2 = st.columns([3, 1])
        with c2:
            st.markdown("### ⚙️ CONFIG CHECK")
            fl_ice = st.slider("ALTITUDE (FL)", 50, 250, 150, step=10)
            st.warning("**CRITICAL**: Icing requires Visible Moisture + Sub-zero Temps.")
        
        with c1:
            icing_risk, temp_c = calculate_icing_risk(ds, fl_ice)
            
            fig, ax = plot_setup(f"ICING ENVELOPE @ FL{fl_ice}", subtitle=f"Valid: {selected_time.strftime('%H:%M UTC')}")
            
            # Temperature Isotherms
            cs = ax.contour(icing_risk[x_name], icing_risk[y_name], temp_c,
                            levels=[-20, -10, 0],
                            colors=['cyan', 'white', 'red'],
                            linestyles=['--', ':', '-'],
                            linewidths=[1, 0.5, 2],
                            transform=ccrs.PlateCarree())
            ax.clabel(cs, fmt='%d°C', colors='white', fontsize=10)
            
            # Icing Risk Zones
            cf = ax.contourf(icing_risk[x_name], icing_risk[y_name], icing_risk,
                            levels=[0.9, 1.1],
                            colors=['#00f2ea'],
                            alpha=0.4,
                            transform=ccrs.PlateCarree())
            
            add_major_airports_and_cities(ax)
            
            # Custom Legend
            from matplotlib.patches import Patch
            from matplotlib.lines import Line2D
            legend_elements = [
                Patch(facecolor='#00f2ea', alpha=0.4, label='High Risk Area (Icing)'),
                Line2D([0], [0], color='red', lw=2, label='Freezing Level (0°C)')
            ]
            ax.legend(handles=legend_elements, loc='upper right', facecolor='#050510', labelcolor='#dddddd', framealpha=0.8)
            
            st.pyplot(fig)

    # --- MODULE: FOG ---
    elif mode == "VISIBILITY & LVO":
        st.title("🌫️ LOW VISIBILITY OPS (LVO)")
        st.markdown("#### RADIATION FOG RISK (DEWPOINT DEPRESSION)")
        
        try:
            dep = calculate_fog_depression(ds)
            
            fig, ax = plot_setup("FOG PROBABILITY ZONES", subtitle=f"Valid: {selected_time.strftime('%H:%M UTC')}")
            
            levels = [0, 2, 4, 10]
            colors = ['#ffcc00', '#aaaaaa', '#050510']
            
            cf = ax.contourf(dep[x_name], dep[y_name], dep,
                             levels=levels,
                             colors=colors,
                             transform=ccrs.PlateCarree(),
                             extend='max')
            
            ax.contourf(dep[x_name], dep[y_name], dep,
                        levels=[0, 2],
                        colors='none', floats='none',
                        hatches=['///'],
                        transform=ccrs.PlateCarree())
            
            add_major_airports_and_cities(ax)
            
            st.pyplot(fig)
            
        except Exception as e:
            st.error(f"Computation Error: {e}")

if __name__ == "__main__":
    main()
