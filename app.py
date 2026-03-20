# =============================================================================
# RENEWABLE ENERGY GIS – FULL FEASIBILITY ENGINE (PHASE 1–4)
# =============================================================================

import streamlit as st
import geopandas as gpd
import pandas as pd
import folium
import rasterio
import rasterio.mask
import rasterio.features
import numpy as np
import networkx as nx

from shapely.geometry import shape, LineString, Point
from pathlib import Path
import tempfile
import zipfile
from streamlit_folium import st_folium
from datetime import datetime

# =============================================================================
# CONFIG
# =============================================================================
st.set_page_config(
    page_title="Renewable GIS – Full PV Feasibility",
    page_icon="☀️",
    layout="wide",
)
st.title("☀️ Renewable Energy – Full GIS & PV Feasibility Tool")

# =============================================================================
# UTIL: LOAD VECTOR
# =============================================================================

def load_vector(upload) -> gpd.GeoDataFrame:
    """Read a ZIP Shapefile, KML, KMZ, or GeoJSON upload into a GeoDataFrame."""
    suffix = Path(upload.name).suffix.lower()
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / upload.name
        p.write_bytes(upload.getbuffer())

        if suffix == ".zip":
            with zipfile.ZipFile(p) as zf:
                zf.extractall(tmp)
            shp_files = list(Path(tmp).rglob("*.shp"))
            if not shp_files:
                raise ValueError("No .shp file found inside the ZIP archive.")
            gdf = gpd.read_file(shp_files[0])

        elif suffix == ".kmz":
            # KMZ is a zipped KML; extract and read
            with zipfile.ZipFile(p) as zf:
                zf.extractall(tmp)
            kml_files = list(Path(tmp).rglob("*.kml"))
            if not kml_files:
                raise ValueError("No .kml file found inside the KMZ archive.")
            gdf = gpd.read_file(kml_files[0], driver="KML")

        elif suffix == ".kml":
            gdf = gpd.read_file(p, driver="KML")

        else:  # .geojson / .json
            gdf = gpd.read_file(p)

    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326)

    return gdf[gdf.geometry.type.isin(["Polygon", "MultiPolygon"])].copy()


# =============================================================================
# MAP
# =============================================================================

def show_map(site, buildable, rows=None, slope_excl=None, cables=None):
    """Render an interactive Folium map with all layers."""
    s = site.to_crs(epsg=4326)
    b = buildable.to_crs(epsg=4326)
    centroid = s.geometry.centroid.iloc[0]
    center = [centroid.y, centroid.x]

    m = folium.Map(location=center, zoom_start=15, tiles="OpenStreetMap")

    folium.GeoJson(
        s.__geo_interface__,
        name="Site Boundary",
        style_function=lambda _x: {"color": "red", "weight": 3, "fillOpacity": 0.05},
    ).add_to(m)

    folium.GeoJson(
        b.__geo_interface__,
        name="Buildable Area",
        style_function=lambda _x: {"color": "green", "weight": 1, "fillOpacity": 0.25},
    ).add_to(m)

    if slope_excl is not None and not slope_excl.empty:
        folium.GeoJson(
            slope_excl.to_crs(epsg=4326).__geo_interface__,
            name="Slope Exclusion",
            style_function=lambda _x: {"color": "orange", "fillOpacity": 0.4},
        ).add_to(m)

    if rows is not None and not rows.empty:
        folium.GeoJson(
            rows.to_crs(epsg=4326).__geo_interface__,
            name="PV Rows",
            style_function=lambda _x: {"color": "blue", "weight": 1},
        ).add_to(m)

    if cables is not None and not cables.empty:
        folium.GeoJson(
            cables.to_crs(epsg=4326).__geo_interface__,
            name="Cable Routes",
            style_function=lambda _x: {"color": "black", "weight": 2},
        ).add_to(m)

    folium.LayerControl().add_to(m)
    st_folium(m, width=1300, height=650)


# =============================================================================
# 1️⃣ SITE BOUNDARY
# =============================================================================
st.header("1️⃣ Site Boundary")

site_file = st.file_uploader(
    "Upload ZIP Shapefile / KML / KMZ / GeoJSON",
    type=["zip", "kml", "kmz", "geojson", "json"],
)

if not site_file:
    st.info("Upload a site boundary file to begin.")
    st.stop()

try:
    site = load_vector(site_file)
except Exception as exc:
    st.error(f"Could not read the file: {exc}")
    st.stop()

if site.empty:
    st.error("No polygon geometries found in the uploaded file.")
    st.stop()

utm = site.estimate_utm_crs()
site = site.to_crs(utm)

site_area_ha = site.geometry.area.sum() / 10_000
buildable = site.copy()

st.metric("Site Area (ha)", round(site_area_ha, 2))

# =============================================================================
# 2️⃣ TERRAIN – SLOPE MASKING
# =============================================================================
st.header("2️⃣ Terrain – Slope Constraint")

dem_file = st.file_uploader("Upload DEM (GeoTIFF) — optional", type=["tif", "tiff"])
slope_exclusion = None
slope_loss_ha = 0.0

if dem_file:
    max_slope = st.slider("Max allowable slope (degrees)", 1, 25, 8)

    with rasterio.open(dem_file) as src:
        site_dem = site.to_crs(src.crs)
        geoms = [g.__geo_interface__ for g in site_dem.geometry]

        try:
            dem_clip, transform = rasterio.mask.mask(src, geoms, crop=True)
        except Exception as exc:
            st.warning(f"DEM masking failed ({exc}). Slope constraint skipped.")
            dem_clip = None

        if dem_clip is not None:
            dem = dem_clip[0].astype(float)
            dem[dem == src.nodata] = np.nan  # replace nodata with NaN

            gy, gx = np.gradient(np.nan_to_num(dem), src.res[1], src.res[0])
            slope = np.degrees(np.arctan(np.sqrt(gx**2 + gy**2)))

            mask_arr = (slope > max_slope).astype("uint8")
            shapes_gen = rasterio.features.shapes(mask_arr, transform=transform)
            polys = [shape(geom) for geom, val in shapes_gen if val == 1]

            if polys:
                slope_exclusion = gpd.GeoDataFrame(
                    geometry=polys, crs=src.crs
                ).to_crs(utm)

                try:
                    buildable = gpd.overlay(buildable, slope_exclusion, how="difference")
                except Exception as exc:
                    st.warning(f"Overlay failed ({exc}). Slope exclusion skipped.")
                    slope_exclusion = None

                if slope_exclusion is not None:
                    slope_loss_ha = (
                        site.geometry.area.sum() - buildable.geometry.area.sum()
                    ) / 10_000
                    st.metric("Slope Excluded Area (ha)", round(slope_loss_ha, 2))
            else:
                st.success("No areas exceed the slope threshold — full site is buildable.")

# Guard: if overlay empties buildable, fall back to full site
if buildable.empty or buildable.geometry.area.sum() == 0:
    st.warning("Buildable area is empty after slope masking. Using full site.")
    buildable = site.copy()

buildable_area_ha = buildable.geometry.area.sum() / 10_000
st.metric("Buildable Area (ha)", round(buildable_area_ha, 2))

# =============================================================================
# 3️⃣ PV CAPACITY ENGINE
# =============================================================================
st.header("3️⃣ PV Capacity Estimation")

c1, c2, c3 = st.columns(3)
module_power  = c1.number_input("Module power (Wp)",    400,  800,  550)
module_width  = c2.number_input("Module width (m)",     1.0,  1.5,  1.1)
module_height = c3.number_input("Module height (m)",    1.5,  2.5,  2.3)

modules_per_table = st.number_input("Modules per table",  10,  40,  28)
row_spacing       = st.number_input("Row spacing (m)",   4.0, 10.0,  6.0)
orientation       = st.selectbox("Row orientation", ["North-South", "East-West"])
dc_ac_ratio       = st.number_input("DC / AC ratio",    1.1,  1.5,  1.25)

# Generate clipped row lines
rows: list = []
union = buildable.unary_union
minx, miny, maxx, maxy = buildable.total_bounds

if orientation == "North-South":
    pos, end = miny, maxy
    def make_line(p):
        return LineString([(minx, p), (maxx, p)])
else:
    pos, end = minx, maxx
    def make_line(p):
        return LineString([(p, miny), (p, maxy)])

while pos < end:
    line = make_line(pos)
    clipped = line.intersection(union)
    if not clipped.is_empty:
        rows.append(clipped)
    pos += row_spacing

rows_gdf = gpd.GeoDataFrame(geometry=rows, crs=utm) if rows else gpd.GeoDataFrame(geometry=[], crs=utm)

table_length     = modules_per_table * module_width
total_row_length = rows_gdf.length.sum() if not rows_gdf.empty else 0.0

tables  = int(total_row_length // table_length)
modules = tables * modules_per_table

dc_mwp  = modules * module_power / 1e6
ac_mw   = dc_mwp / dc_ac_ratio if dc_ac_ratio > 0 else 0.0

st.subheader("📊 Capacity Results")
m1, m2, m3 = st.columns(3)
m1.metric("DC Capacity (MWp)", round(dc_mwp, 2))
m2.metric("AC Capacity (MW)",  round(ac_mw,  2))
m3.metric("Total Modules",     f"{modules:,}")

# =============================================================================
# 4️⃣ CABLE ROUTING
# =============================================================================
st.header("4️⃣ Cable Routing")

enable_routing = st.checkbox("Enable cable routing", value=True)
cables_gdf     = None
total_cable_km = 0.0

if enable_routing and not rows_gdf.empty:
    with st.spinner("Computing cable routes…"):
        inverter     = buildable.geometry.centroid.iloc[0]
        step         = row_spacing
        union_poly   = buildable.unary_union

        # Build grid nodes inside buildable polygon
        xs = np.arange(minx, maxx + step, step)
        ys = np.arange(miny, maxy + step, step)

        nodes = [
            (float(x), float(y))
            for x in xs
            for y in ys
            if union_poly.contains(Point(x, y))
        ]

        if nodes:
            G = nx.Graph()
            node_set = set(nodes)
            G.add_nodes_from(nodes)

            for x, y in nodes:
                for dx, dy in [(step, 0), (0, step)]:
                    nbr = (round(x + dx, 6), round(y + dy, 6))
                    # Fuzzy match – find closest node within 1 cm
                    match = next(
                        (n for n in node_set if abs(n[0]-nbr[0]) < 0.01 and abs(n[1]-nbr[1]) < 0.01),
                        None,
                    )
                    if match:
                        G.add_edge((x, y), match, weight=step)

            inverter_node = min(nodes, key=lambda n: Point(n).distance(inverter))
            cable_lines   = []

            for geom in rows_gdf.geometry:
                start      = geom.centroid
                start_node = min(nodes, key=lambda n: Point(n).distance(start))
                try:
                    path = nx.shortest_path(G, start_node, inverter_node, weight="weight")
                    cable_lines.append(LineString(path))
                except nx.NetworkXNoPath:
                    pass

            if cable_lines:
                cables_gdf     = gpd.GeoDataFrame(geometry=cable_lines, crs=utm)
                total_cable_km = cables_gdf.length.sum() / 1000
                st.metric("Total Cable Length (km)", round(total_cable_km, 2))
            else:
                st.info("No cable paths could be computed (graph may be disconnected).")
        else:
            st.info("No grid nodes inside the buildable area — cable routing skipped.")

# =============================================================================
# 5️⃣ CONSTRAINT REPORT (EXCEL)
# =============================================================================
st.header("5️⃣ Constraint Report")

summary = pd.DataFrame({
    "Metric": [
        "Site Area (ha)",
        "Buildable Area (ha)",
        "Slope Excluded Area (ha)",
        "DC Capacity (MWp)",
        "AC Capacity (MW)",
        "Total Cable Length (km)",
        "EPSG / CRS",
        "Date",
    ],
    "Value": [
        round(site_area_ha,     2),
        round(buildable_area_ha, 2),
        round(slope_loss_ha,    2),
        round(dc_mwp,           2),
        round(ac_mw,            2),
        round(total_cable_km,   2),
        utm.srs,
        datetime.now().strftime("%Y-%m-%d"),
    ],
})

design = pd.DataFrame({
    "Parameter": [
        "Module power (Wp)",
        "Module width (m)",
        "Module height (m)",
        "Modules per table",
        "Row spacing (m)",
        "Orientation",
        "DC/AC ratio",
    ],
    "Value": [
        module_power,
        module_width,
        module_height,
        modules_per_table,
        row_spacing,
        orientation,
        dc_ac_ratio,
    ],
})

with tempfile.TemporaryDirectory() as tmp:
    report_path = Path(tmp) / "PV_Feasibility_Report.xlsx"
    with pd.ExcelWriter(report_path, engine="xlsxwriter") as writer:
        summary.to_excel(writer, sheet_name="Summary", index=False)
        design.to_excel(writer,  sheet_name="Design",  index=False)

    with open(report_path, "rb") as f:
        st.download_button(
            "⬇ Download Feasibility Report",
            data=f.read(),
            file_name="PV_Feasibility_Report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

# =============================================================================
# 🗺️ MAP VIEW
# =============================================================================
st.header("🗺️ Map View")
show_map(site, buildable, rows_gdf, slope_exclusion, cables_gdf)
