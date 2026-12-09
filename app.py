from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import hashlib
import tempfile
import xml.etree.ElementTree as ET
import colorsys
import numpy as np

import geopandas as gpd
import pandas as pd
import streamlit as st
import folium
from folium.plugins import Draw
from streamlit_folium import st_folium
from shapely.geometry import shape, Polygon, MultiPolygon, GeometryCollection, Point, MultiPoint
from shapely.ops import unary_union
from shapely import make_valid, voronoi_polygons
from shapely.strtree import STRtree
from satellite_health import run_annual_health_analysis
from crop_ml import run_aoi_crop_classification


ROOT = Path(__file__).resolve().parent
GROUND_TRUTH_FILE = ROOT / "data" / "processed" / "ground_truth_clean.gpkg"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

st.set_page_config(
    page_title="Pakistan Crop Intelligence",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ---------------------------------------------------------------------
# AOI INPUT HELPERS
# ---------------------------------------------------------------------

def local_name(tag):
    return tag.rsplit("}", 1)[-1]


def parse_kml_coordinates(text):
    coords = []
    for token in (text or "").strip().split():
        values = token.split(",")
        if len(values) >= 2:
            try:
                coords.append((float(values[0]), float(values[1])))
            except ValueError:
                continue
    return coords


def parse_kml_bytes(kml_bytes):
    """Read polygon and multipolygon geometries from KML without GDAL KML support."""
    root = ET.fromstring(kml_bytes)
    polygons = []

    for placemark in root.iter():
        if local_name(placemark.tag) != "Placemark":
            continue

        for polygon_node in placemark.iter():
            if local_name(polygon_node.tag) != "Polygon":
                continue

            rings = []
            for ring_node in polygon_node.iter():
                if local_name(ring_node.tag) != "LinearRing":
                    continue

                coord_node = next(
                    (n for n in ring_node.iter()
                     if local_name(n.tag) == "coordinates"),
                    None
                )
                if coord_node is not None:
                    ring = parse_kml_coordinates(coord_node.text)
                    if len(ring) >= 4:
                        rings.append(ring)

            if rings:
                try:
                    polygons.append(Polygon(rings[0], rings[1:]))
                except Exception:
                    pass

    if not polygons:
        raise ValueError(
            "No polygon geometry found in KML. "
            "Please upload a KML containing polygon features."
        )

    return clean_polygonal(unary_union(polygons))


def clean_polygonal(geometry):
    if geometry is None or geometry.is_empty:
        raise ValueError("The uploaded boundary has no geometry.")

    geometry = make_valid(geometry)

    if isinstance(geometry, Polygon):
        result = geometry
    elif isinstance(geometry, MultiPolygon):
        result = geometry
    else:
        parts = []

        def collect(g):
            if isinstance(g, Polygon):
                parts.append(g)
            elif isinstance(g, MultiPolygon):
                parts.extend(list(g.geoms))
            elif isinstance(g, GeometryCollection):
                for child in g.geoms:
                    collect(child)

        collect(geometry)
        if not parts:
            raise ValueError("AOI must contain polygon geometry.")
        result = unary_union(parts)

    if result.is_empty:
        raise ValueError("AOI polygon is empty.")

    return result


def load_uploaded_aoi(uploaded_files):
    """Load one AOI from KML, KMZ, GeoJSON, or individual shapefile components."""
    if not uploaded_files:
        return None, None

    file_map = {Path(f.name).name.lower(): f for f in uploaded_files}
    suffixes = {Path(f.name).suffix.lower() for f in uploaded_files}

    # Shapefile: require all core components, including projection file.
    shp_names = [n for n in file_map if n.endswith(".shp")]
    if shp_names:
        shp_name = shp_names[0]
        stem = Path(shp_name).stem.lower()
        required = [f"{stem}.shp", f"{stem}.shx", f"{stem}.dbf", f"{stem}.prj"]
        missing = [name for name in required if name not in file_map]
        if missing:
            raise ValueError(
                "Shapefile is incomplete. Please upload these files "
                "together: .shp, .shx, .dbf and .prj. Missing: "
                + ", ".join(missing)
            )

        with tempfile.TemporaryDirectory() as temp_dir:
            for name, uploaded in file_map.items():
                if Path(name).stem.lower() == stem:
                    Path(temp_dir, uploaded.name).write_bytes(uploaded.getvalue())

            gdf = gpd.read_file(Path(temp_dir) / file_map[shp_name].name)

        if gdf.crs is None:
            raise ValueError("Shapefile CRS is missing. Include a valid .prj file.")
        gdf = gdf.to_crs("EPSG:4326")
        geom = clean_polygonal(unary_union(gdf.geometry.dropna().tolist()))
        return geom, "Shapefile: " + file_map[shp_name].name

    # KMZ: extract the first KML document from the archive.
    kmz_files = [f for f in uploaded_files if Path(f.name).suffix.lower() == ".kmz"]
    if kmz_files:
        with ZipFile(BytesIO(kmz_files[0].getvalue())) as archive:
            kml_names = [n for n in archive.namelist() if n.lower().endswith(".kml")]
            if not kml_names:
                raise ValueError("KMZ archive does not contain a KML file.")
            preferred = next(
                (n for n in kml_names if Path(n).name.lower() == "doc.kml"),
                kml_names[0]
            )
            geom = parse_kml_bytes(archive.read(preferred))
        return geom, "KMZ: " + kmz_files[0].name

    # KML
    kml_files = [f for f in uploaded_files if Path(f.name).suffix.lower() == ".kml"]
    if kml_files:
        geom = parse_kml_bytes(kml_files[0].getvalue())
        return geom, "KML: " + kml_files[0].name

    # GeoJSON (additional supported format)
    geojson_files = [
        f for f in uploaded_files
        if Path(f.name).suffix.lower() in [".geojson", ".json"]
    ]
    if geojson_files:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / geojson_files[0].name
            path.write_bytes(geojson_files[0].getvalue())
            gdf = gpd.read_file(path)

        if gdf.crs is None:
            gdf = gdf.set_crs("EPSG:4326")
        else:
            gdf = gdf.to_crs("EPSG:4326")

        geom = clean_polygonal(unary_union(gdf.geometry.dropna().tolist()))
        return geom, "GeoJSON: " + geojson_files[0].name

    raise ValueError(
        "Unsupported input. Upload KML, KMZ, GeoJSON, or all required "
        "Shapefile components (.shp, .shx, .dbf, .prj)."
    )


# ---------------------------------------------------------------------
# DATA AND CLASSIFICATION HELPERS
# ---------------------------------------------------------------------

@st.cache_data(show_spinner="Loading Pakistan ground-truth dataset...")
def load_ground_truth(file_path, modified_time):
    gdf = gpd.read_file(file_path, layer="ground_truth")
    if gdf.crs is None:
        raise ValueError("Ground-truth GeoPackage has no CRS.")
    return gdf


def class_colors(labels):
    """Deterministic distinct colours for crop labels."""
    labels = sorted(set(str(x) for x in labels))
    colors = {}
    for i, label in enumerate(labels):
        hue = (i * 0.618033988749895) % 1.0
        r, g, b = colorsys.hsv_to_rgb(hue, 0.68, 0.88)
        colors[label] = "#{:02X}{:02X}{:02X}".format(
            int(r * 255), int(g * 255), int(b * 255)
        )
    if "Conflicting labels" in labels:
        colors["Conflicting labels"] = "#666666"
    return colors


def make_unique_points(points_gdf, class_field):
    """Combine observations at identical coordinates without silently choosing a class."""
    work = points_gdf.copy()
    work["x_key"] = work.geometry.x.round(2)
    work["y_key"] = work.geometry.y.round(2)

    records = []
    for (x, y), group in work.groupby(["x_key", "y_key"], sort=False):
        labels = sorted({
            str(v).strip()
            for v in group[class_field].dropna()
            if str(v).strip() and str(v).strip().lower() != "nan"
        })

        if len(labels) == 1:
            class_label = labels[0]
        elif len(labels) == 0:
            class_label = "Unknown"
        else:
            class_label = "Conflicting labels"

        records.append({
            "class_label": class_label,
            "source_labels": " | ".join(labels),
            "sample_count": int(len(group)),
            "geometry": Point(float(x), float(y))
        })

    return gpd.GeoDataFrame(records, geometry="geometry", crs=points_gdf.crs)


def polygon_parts(geometry):
    if geometry.is_empty:
        return []
    if isinstance(geometry, Polygon):
        return [geometry]
    if isinstance(geometry, MultiPolygon):
        return list(geometry.geoms)
    if isinstance(geometry, GeometryCollection):
        result = []
        for child in geometry.geoms:
            result.extend(polygon_parts(child))
        return result
    return []


def run_voronoi_classification(aoi_wgs84, classification_type, season=None):
    if not GROUND_TRUTH_FILE.exists():
        raise FileNotFoundError(f"Ground-truth file not found: {GROUND_TRUTH_FILE}")

    gt = load_ground_truth(str(GROUND_TRUTH_FILE), GROUND_TRUTH_FILE.stat().st_mtime)
    required = ["Season_clean", "Land_clean", "Description_clean", "geometry"]
    missing = [c for c in required if c not in gt.columns]
    if missing:
        raise ValueError("Ground-truth dataset is missing fields: " + ", ".join(missing))

    # Work in a suitable projected CRS so Voronoi geometry and area are metric.
    aoi_wgs = gpd.GeoDataFrame({"name": ["AOI"]}, geometry=[aoi_wgs84], crs="EPSG:4326")
    metric_crs = aoi_wgs.estimate_utm_crs() or "EPSG:6933"
    aoi_metric = aoi_wgs.to_crs(metric_crs).geometry.iloc[0]

    subset = gt.copy()
    subset["land_key"] = subset["Land_clean"].astype(str).str.strip().str.casefold()
    if classification_type == "Crop":
        class_field = "Description_clean"
        class_title = "Crop type"
        subset["season_key"] = subset["Season_clean"].astype(str).str.strip().str.casefold()
        subset = subset[
            (subset["land_key"] == "cropland")
            & (subset["season_key"] == str(season).casefold())
        ].copy()
    elif classification_type == "LULC":
        class_field = "Land_clean"
        class_title = "Land-cover class"
        # LULC uses every recorded land class and does not apply a crop-season filter.
        subset = subset[subset[class_field].notna()].copy()
    else:
        raise ValueError("Classification type must be Crop or LULC.")

    subset = subset[subset.geometry.notna() & subset[class_field].notna()].copy()
    if subset.empty:
        raise ValueError(f"No valid {classification_type} ground-truth observations are available.")

    subset = subset.to_crs(metric_crs)
    subset = subset[subset.geometry.intersects(aoi_metric)].copy()
    if subset.empty:
        raise ValueError(f"No {classification_type} ground-truth points fall inside this AOI.")

    unique_points = make_unique_points(subset, class_field)
    if len(unique_points) > 30000:
        raise ValueError(
            f"This AOI contains {len(unique_points):,} unique locations. "
            "Version 1 limits a single Voronoi run to 30,000 locations. Please use a smaller AOI."
        )

    labels_for_colors = list(unique_points["class_label"].unique())
    colors = class_colors(labels_for_colors)
    unique_points["color"] = unique_points["class_label"].map(colors)

    if len(unique_points) == 1:
        cells = [aoi_metric]
        cell_source_indices = [0]
    else:
        point_geometries = list(unique_points.geometry)
        diagram = voronoi_polygons(MultiPoint(point_geometries), extend_to=aoi_metric.envelope)
        cells = list(diagram.geoms)
        tree = STRtree(point_geometries)
        cell_source_indices = [int(tree.nearest(cell.representative_point())) for cell in cells]

    polygon_records = []
    for cell, source_index in zip(cells, cell_source_indices):
        clipped = cell.intersection(aoi_metric)
        if clipped.is_empty:
            continue
        source = unique_points.iloc[source_index]
        for part in polygon_parts(clipped):
            if part.area <= 0:
                continue
            polygon_records.append({
                "class_label": source["class_label"],
                "source_labels": source["source_labels"],
                "sample_count": int(source["sample_count"]),
                "color": source["color"],
                "area_ha": float(part.area / 10000.0),
                "geometry": part
            })

    if not polygon_records:
        raise ValueError("Voronoi construction produced no polygon area.")

    polygons_metric = gpd.GeoDataFrame(polygon_records, geometry="geometry", crs=metric_crs)
    points_wgs = unique_points.to_crs("EPSG:4326")
    polygons_wgs = polygons_metric.to_crs("EPSG:4326")

    stats = (
        polygons_metric.groupby("class_label", dropna=False)
        .agg(
            area_ha=("area_ha", "sum"),
            ground_truth_records=("sample_count", "sum"),
            voronoi_regions=("class_label", "size")
        )
        .reset_index()
    )
    total_area = float(stats["area_ha"].sum())
    stats["area_percent"] = stats["area_ha"] / total_area * 100 if total_area > 0 else 0
    stats = stats.sort_values("area_ha", ascending=False)

    return {
        "polygons": polygons_wgs,
        "points": points_wgs,
        "stats": stats,
        "colors": colors,
        "classification_type": classification_type,
        "class_field": class_field,
        "class_title": class_title,
        "season": season if classification_type == "Crop" else "All records",
        "metric_crs": str(metric_crs),
        "total_area_ha": total_area,
        "unique_locations": len(unique_points),
        "source_records": int(len(subset))
    }


# ---------------------------------------------------------------------
# MAP
# ---------------------------------------------------------------------

def build_map(aoi, result=None):
    if aoi is not None:
        center_point = aoi.centroid
        center = [center_point.y, center_point.x]
    else:
        center = [30.5, 69.5]

    # OpenStreetMap is the default basemap. Satellite imagery is selectable.
    m = folium.Map(
        location=center,
        zoom_start=6 if aoi is None else 11,
        tiles=None,
        control_scale=True,
        prefer_canvas=True
    )

    folium.TileLayer(
        tiles="OpenStreetMap",
        name="OpenStreetMap",
        overlay=False,
        control=True,
        show=True
    ).add_to(m)

    folium.TileLayer(
        tiles=("https://server.arcgisonline.com/ArcGIS/rest/services/"
               "World_Imagery/MapServer/tile/{z}/{y}/{x}"),
        attr="Tiles &copy; Esri — Sources: Esri, Maxar, Earthstar Geographics, "
             "and the GIS User Community",
        name="Satellite Imagery (Esri)",
        overlay=False,
        control=True,
        show=False
    ).add_to(m)

    Draw(
        export=False,
        position="topleft",
        draw_options={
            "polyline": False,
            "polygon": True,
            "rectangle": True,
            "circle": False,
            "marker": False,
            "circlemarker": False
        },
        edit_options={"edit": True, "remove": True}
    ).add_to(m)

    if aoi is not None:
        aoi_gdf = gpd.GeoDataFrame(
            geometry=[aoi],
            crs="EPSG:4326"
        )
        folium.GeoJson(
            aoi_gdf.to_json(),
            name="Study Area Boundary",
            style_function=lambda feature: {
                "color": "#111111",
                "weight": 3,
                "fillColor": "#FFFFFF",
                "fillOpacity": 0.04
            },
            tooltip="Uploaded / drawn study area"
        ).add_to(m)

        minx, miny, maxx, maxy = aoi.bounds
        m.fit_bounds([[miny, minx], [maxy, maxx]])

    if result is not None:
        polygons = result["polygons"]
        points = result["points"]

        if not polygons.empty:
            folium.GeoJson(
                polygons.to_json(),
                name="Voronoi Crop Regions",
                style_function=lambda feature: {
                    "color": "#333333",
                    "weight": 0.7,
                    "fillColor": feature["properties"].get("color", "#999999"),
                    "fillOpacity": 0.55
                },
                tooltip=folium.GeoJsonTooltip(
                    fields=["class_label", "area_ha", "sample_count"],
                    aliases=[result["class_title"] + ":", "Region area (ha):", "Source records:"],
                    localize=True,
                    sticky=False
                )
            ).add_to(m)

        if not points.empty:
            folium.GeoJson(
                points.to_json(),
                name="Actual Ground-Truth Points",
                marker=folium.CircleMarker(
                    radius=4,
                    color="#202020",
                    weight=1,
                    fill=True,
                    fill_opacity=0.95
                ),
                style_function=lambda feature: {
                    "color": "#202020",
                    "fillColor": feature["properties"].get("color", "#333333"),
                    "fillOpacity": 1.0,
                    "weight": 1
                },
                tooltip=folium.GeoJsonTooltip(
                    fields=["class_label", "sample_count", "source_labels"],
                    aliases=["Observed " + result["class_title"].lower() + ":", "Records at location:", "Original label(s):"],
                    sticky=True
                )
            ).add_to(m)

        # Persistent legend for the crop classes displayed on the map.
        legend_items = []
        for crop_label, crop_color in sorted(result["colors"].items()):
            legend_items.append(
                f'<div style="display:flex;align-items:center;margin:4px 0;">'
                f'<span style="display:inline-block;width:13px;height:13px;'
                f'background:{crop_color};border:1px solid #333;'
                f'margin-right:7px;flex-shrink:0;"></span>'
                f'<span>{crop_label}</span></div>'
            )

        legend_html = (
            '<div style="position:fixed;bottom:28px;right:18px;z-index:9999;'
            'background:rgba(255,255,255,0.96);padding:11px 13px;'
            'border:1px solid #777;border-radius:6px;'
            'box-shadow:0 2px 8px rgba(0,0,0,0.25);'
            'max-height:260px;max-width:230px;overflow-y:auto;'
            'font-family:Arial,sans-serif;font-size:12px;color:#222;">'
            '<div style="font-weight:bold;font-size:13px;'
            'border-bottom:1px solid #bbb;padding-bottom:6px;margin-bottom:6px;">'
            f'{result["classification_type"]} Classification Legend</div>'
            + "".join(legend_items) +
            '<div style="border-top:1px solid #bbb;margin-top:7px;'
            'padding-top:6px;font-size:11px;color:#555;">'
            f'Coloured regions: nearest ground-truth {result["class_title"].lower()}<br>'
            'Points: actual ground-truth locations</div></div>'
        )
        m.get_root().html.add_child(folium.Element(legend_html))

    folium.LayerControl(collapsed=False).add_to(m)
    return m


# ---------------------------------------------------------------------
# STREAMLIT INTERFACE
# ---------------------------------------------------------------------

st.title("🌾 Pakistan Crop Intelligence Dashboard")
st.caption(
    "Version 2.1 | Crop and LULC ground-truth spatial analysis | "
    "OpenStreetMap + crop points + exploratory Voronoi regions"
)

if "aoi" not in st.session_state:
    st.session_state["aoi"] = None
if "aoi_source" not in st.session_state:
    st.session_state["aoi_source"] = "Not selected"
if "classification_result" not in st.session_state:
    st.session_state["classification_result"] = None

with st.sidebar:
    st.header("1. Study Area")
    uploaded_files = st.file_uploader(
        "Upload boundary files",
        type=["shp", "shx", "dbf", "prj", "cpg", "kml", "kmz", "geojson", "json"],
        accept_multiple_files=True,
        help=(
            "For Shapefile, select all matching .shp, .shx, .dbf and .prj "
            "components together. ZIP is not required."
        )
    )

    upload_signature = None
    if uploaded_files:
        upload_signature = tuple(sorted(
            (f.name, hashlib.sha256(f.getvalue()).hexdigest())
            for f in uploaded_files
        ))

    if uploaded_files and upload_signature != st.session_state.get("loaded_upload_signature"):
        try:
            new_aoi, source_name = load_uploaded_aoi(uploaded_files)
            st.session_state["aoi"] = new_aoi
            st.session_state["aoi_source"] = source_name
            st.session_state["classification_result"] = None
            st.session_state["satellite_health_result"] = None
            st.session_state["loaded_upload_signature"] = upload_signature
            st.success("Boundary loaded: " + source_name)
        except Exception as exc:
            st.error(str(exc))

    if st.button("Clear study area and results", use_container_width=True):
        st.session_state["aoi"] = None
        st.session_state["aoi_source"] = "Not selected"
        st.session_state["classification_result"] = None
        st.session_state["satellite_health_result"] = None
        # Prevent the still-selected uploader files from being reloaded
        # immediately after clearing the AOI.
        st.session_state["loaded_upload_signature"] = upload_signature
        st.rerun()

    st.divider()
    st.header("2. Classification Settings")
    classification_type = st.selectbox("Classification type", ["Crop", "LULC"])
    if classification_type == "Crop":
        season = st.selectbox("Agricultural season", ["Kharif", "Rabi"])
        st.caption("Crop classes come from Description. Only Land = Cropland records in the selected season are used.")
    else:
        season = None
        st.caption("LULC classes come directly from Land. All available records are used; no crop-season filter is applied.")

    st.divider()
    st.header("3. Ground Truth")
    st.write("Source: cleaned Pakistan Agricultural Ground Truthing Survey 2022–2023")
    st.write("Expected records: 136,822")
    st.write("Ground-truth CRS: EPSG:4326")

    st.divider()
    st.caption("Crop labels use Description; LULC labels use Land. Satellite crop-health analysis uses Copernicus Sentinel-2.")

ground_truth_available = GROUND_TRUTH_FILE.exists()
if not ground_truth_available:
    st.warning(
        "Ground-truth GeoPackage is not installed. Satellite Crop Health can still run, "
        "but local Crop/LULC Voronoi analysis and survey crop-reference summaries will be unavailable. "
        "For your private local copy, place ground_truth_clean.gpkg in data\\processed."
    )

aoi = st.session_state["aoi"]
result = st.session_state["classification_result"]

if aoi is None:
    st.info(
        "Draw a polygon or rectangle on the map, or upload a KML, KMZ, "
        "GeoJSON or complete set of Shapefile components."
    )
else:
    st.success("Study area ready: " + st.session_state["aoi_source"])

st.subheader("Interactive Map")
st.caption(
    "Use the polygon or rectangle drawing tools at the upper-left of the map. "
    "OpenStreetMap requires an internet connection for its basemap tiles; "
    "all ground-truth processing remains local."
)

map_object = build_map(aoi, result)

map_data = st_folium(
    map_object,
    height=650,
    use_container_width=True,
    returned_objects=["last_active_drawing"],
    key="crop_intelligence_map"
)

drawing = map_data.get("last_active_drawing") if map_data else None

if drawing and drawing.get("geometry"):
    try:
        drawn_geometry = clean_polygonal(shape(drawing["geometry"]))
        st.session_state["aoi"] = drawn_geometry
        st.session_state["aoi_source"] = "Drawn on map"
        st.session_state["classification_result"] = None
        st.session_state["satellite_health_result"] = None
        aoi = drawn_geometry
        st.success("Drawn study boundary captured. Click Generate Classification Map.")
    except Exception as exc:
        st.warning("Could not use drawn geometry: " + str(exc))

col1, col2 = st.columns([1, 3])
with col1:
    run_button = st.button(
        "🌾 Generate Classification Map",
        type="primary",
        use_container_width=True,
        disabled=(st.session_state["aoi"] is None or not ground_truth_available)
    )
with col2:
    st.caption(
        "Creates nearest-ground-truth Voronoi regions clipped to your AOI "
        "and displays the original observation points."
    )

if run_button:
    try:
        with st.spinner(f"Building {classification_type} regions from ground-truth observations..."):
            new_result = run_voronoi_classification(
                st.session_state["aoi"],
                classification_type,
                season
            )
            st.session_state["classification_result"] = new_result
        st.rerun()
    except Exception as exc:
        st.error("Classification could not be completed: " + str(exc))

result = st.session_state["classification_result"]

if result is not None:
    st.divider()
    st.header(result["classification_type"] + " Classification Results")

    if result["classification_type"] != classification_type or (classification_type == "Crop" and result["season"] != season):
        st.warning("The displayed result uses different settings. Click Generate Classification Map to refresh it.")

    metric1, metric2, metric3, metric4 = st.columns(4)
    metric1.metric("AOI area represented", f"{result['total_area_ha']:,.2f} ha")
    metric2.metric("Ground-truth records", f"{result['source_records']:,}")
    metric3.metric("Unique locations", f"{result['unique_locations']:,}")
    metric4.metric(result["class_title"] + " classes", f"{result['stats']['class_label'].nunique():,}")

    st.subheader(result["class_title"] + " Area Statistics")
    st.dataframe(
        result["stats"].style.format({
            "area_ha": "{:,.2f}",
            "area_percent": "{:.2f}%"
        }),
        use_container_width=True,
        hide_index=True
    )

    try:
        import plotly.express as px

        chart = px.bar(
            result["stats"],
            x="class_label",
            y="area_ha",
            color="class_label",
            color_discrete_map=result["colors"],
            title="Voronoi region area by ground-truth " + result["class_title"].lower(),
            labels={
                "class_label": "Ground-truth " + result["class_title"].lower(),
                "area_ha": "Area (hectares)"
            }
        )
        chart.update_layout(
            showlegend=False,
            xaxis_tickangle=-45,
            height=430
        )
        st.plotly_chart(chart, use_container_width=True)
    except Exception:
        pass

    st.subheader(result["classification_type"] + " Class Colour Legend")
    legend_cols = st.columns(4)
    for index, row in result["stats"].reset_index(drop=True).iterrows():
        with legend_cols[index % 4]:
            color = result["colors"].get(row["class_label"], "#777777")
            st.markdown(
                f'<span style="display:inline-block;width:13px;height:13px;'
                f'background:{color};border:1px solid #444;margin-right:7px;"></span>'
                f'{row["class_label"]}',
                unsafe_allow_html=True
            )

    st.divider()
    st.subheader("Download Results")

    polygons = result["polygons"]
    points = result["points"]

    output_prefix = "crop" if result["classification_type"] == "Crop" else "lulc"
    polygon_path = OUTPUT_DIR / f"{output_prefix}_voronoi_regions.gpkg"
    point_path = OUTPUT_DIR / f"{output_prefix}_ground_truth_points_in_aoi.gpkg"
    stats_path = OUTPUT_DIR / f"{output_prefix}_area_statistics.csv"

    polygons.to_file(
        polygon_path,
        layer=f"{output_prefix}_voronoi_regions",
        driver="GPKG"
    )
    points.to_file(
        point_path,
        layer="ground_truth_points",
        driver="GPKG"
    )
    result["stats"].to_csv(stats_path, index=False, encoding="utf-8-sig")

    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            f"Download {result['classification_type'].lower()} polygons (GPKG)",
            data=polygon_path.read_bytes(),
            file_name=f"{output_prefix}_voronoi_regions.gpkg",
            mime="application/geopackage+sqlite3",
            use_container_width=True
        )
    with d2:
        st.download_button(
            "Download ground-truth points (GPKG)",
            data=point_path.read_bytes(),
            file_name=f"{output_prefix}_ground_truth_points_in_aoi.gpkg",
            mime="application/geopackage+sqlite3",
            use_container_width=True
        )
    with d3:
        st.download_button(
            "Download area statistics (CSV)",
            data=stats_path.read_bytes(),
            file_name=f"{output_prefix}_area_statistics.csv",
            mime="text/csv",
            use_container_width=True
        )

    st.warning(
        "Interpretation: each coloured region is assigned to its nearest "
        "ground-truth observation using the selected source column. These are "
        "exploratory Voronoi regions, not surveyed field boundaries or a validated "
        "satellite-derived crop/LULC classification. Area totals represent the AOI "
        "partitioned by nearest sample locations, not independently mapped class areas."
    )

st.divider()
st.caption(
    "Pakistan Crop Intelligence | Version 2 | Local GIS + Copernicus Sentinel-2 | "
    "Prepared from the supplied 2022–2023 ground-truth dataset"
)


# ---------------------------------------------------------------------
# VERSION 2: COPERNICUS SENTINEL-2 CROP HEALTH MONITORING
# ---------------------------------------------------------------------

st.divider()
st.header("🛰️ Satellite Crop Health Monitoring | Version 2")
st.caption(
    "Retrieve Sentinel-2 L2A observations from Copernicus Data Space for the selected AOI and year. "
    "NDVI/EVI and indicative vegetation-health area are calculated from cloud-screened imagery."
)

if "satellite_health_result" not in st.session_state:
    st.session_state["satellite_health_result"] = None

if aoi is None:
    st.info("Draw or upload an AOI above to enable Copernicus satellite analysis.")
else:
    sat_col1, sat_col2, sat_col3 = st.columns([1, 1, 1])
    with sat_col1:
        satellite_year = st.selectbox("Satellite analysis year", list(range(2026, 2017, -1)), index=3, key="satellite_year")
    with sat_col2:
        satellite_cloud = st.slider("Maximum scene cloud cover (%)", 0, 80, 30, 5, key="satellite_cloud")
    with sat_col3:
        st.metric("Selected AOI", st.session_state.get("aoi_source", "User AOI"))

    st.caption(
        "The app requests 12 monthly composites for the selected year. Months without usable observations are skipped. "
        "Processing is limited to approximately 810,000 output pixels per AOI to protect the public app's resources."
    )

    try:
        copernicus_id = st.secrets["copernicus"]["client_id"]
        copernicus_secret = st.secrets["copernicus"]["client_secret"]
        copernicus_ready = bool(copernicus_id and copernicus_secret)
    except Exception:
        copernicus_id, copernicus_secret = None, None
        copernicus_ready = False

    if not copernicus_ready:
        st.warning(
            "Copernicus credentials are not configured. Add the OAuth client ID and secret to "
            "`.streamlit/secrets.toml` locally, or to Streamlit Community Cloud → App settings → Secrets. "
            "Never place credentials in app.py or GitHub."
        )

    if st.button(
        "☁️ Retrieve Sentinel-2 & Calculate Crop Health",
        type="primary",
        use_container_width=True,
        disabled=(not copernicus_ready),
        key="run_satellite_health"
    ):
        try:
            progress = st.progress(0, text="Connecting securely to Copernicus Data Space...")
            with st.spinner("Searching and processing monthly Sentinel-2 L2A imagery. This can take several minutes..."):
                satellite_result = run_annual_health_analysis(
                    st.session_state["aoi"],
                    int(satellite_year),
                    int(satellite_cloud),
                    str(copernicus_id),
                    str(copernicus_secret),
                    OUTPUT_DIR / "satellite"
                )
            progress.progress(100, text="Satellite processing completed.")
            st.session_state["satellite_health_result"] = satellite_result
            st.success(
                f"Completed {satellite_year} analysis. Usable monthly observations: "
                + (", ".join(satellite_result["monthly"].loc[satellite_result["monthly"]["mean_ndvi"].notna(), "month"].tolist()) or "None")
            )
        except Exception as exc:
            st.error("Satellite analysis failed: " + str(exc))

sat_result = st.session_state.get("satellite_health_result")
if sat_result is not None:
    if sat_result["year"] != satellite_year:
        st.info("A previous year's satellite result is shown. Run the analysis again to update it.")

    st.subheader(f"Sentinel-2 Crop Health Summary — {sat_result['year']}")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Mean NDVI", f"{sat_result['mean_ndvi']:.3f}")
    k2.metric("Mean EVI", f"{sat_result['mean_evi']:.3f}")
    k3.metric("Valid observed area", f"{sat_result['valid_area_ha']:,.1f} ha")
    k4.metric("Output resolution", f"{sat_result['resolution_m']:.1f} m")

    # Map overlays are reprojected to geographic bounds for Folium display.
    import matplotlib.pyplot as plt
    from rasterio.warp import transform_bounds
    from rasterio.transform import array_bounds

    sat_profile = sat_result["profile"]
    raster_bounds = array_bounds(sat_profile["height"], sat_profile["width"], sat_profile["transform"])
    west, south, east, north = transform_bounds(
        sat_profile["crs"], "EPSG:4326", *raster_bounds, densify_pts=21
    )

    def raster_png(array, cmap_name, vmin, vmax):
        cmap = plt.get_cmap(cmap_name)
        normalized = np.clip((array - vmin) / (vmax - vmin), 0, 1)
        rgba = cmap(np.nan_to_num(normalized, nan=0.0))
        rgba[~np.isfinite(array), 3] = 0
        return (rgba * 255).astype("uint8")

    # Load survey crop observations once so map markers and sample-count charts agree.
    crop_reference_points = None
    crop_reference_all = None
    if GROUND_TRUTH_FILE.exists():
        gt_for_satellite = load_ground_truth(str(GROUND_TRUTH_FILE), GROUND_TRUTH_FILE.stat().st_mtime)
        crop_reference_all = gt_for_satellite[
            (gt_for_satellite["Land_clean"].astype(str).str.casefold() == "cropland")
            & gt_for_satellite["Description_clean"].notna()
        ].copy().to_crs("EPSG:4326")
        crop_reference_all = crop_reference_all[
            crop_reference_all.geometry.intersects(st.session_state["aoi"])
        ].copy()
        crop_reference_points = crop_reference_all
        if len(crop_reference_points) > 5000:
            crop_reference_points = crop_reference_points.sample(5000, random_state=42)

    map_tabs = st.tabs(["NDVI Map", "EVI Map", "Vegetation Health Map"])
    map_specs = [
        ("NDVI", sat_result["ndvi"], "RdYlGn", -0.2, 0.9),
        ("EVI", sat_result["evi"], "RdYlGn", -0.2, 0.9),
        ("Vegetation health", sat_result["health"].astype("float32"), "RdYlGn", 1, 4),
    ]
    for tab, (layer_name, layer_array, cmap_name, vmin, vmax) in zip(map_tabs, map_specs):
        with tab:
            sat_map = folium.Map(
                location=[(south + north) / 2, (west + east) / 2],
                zoom_start=11, tiles=None, control_scale=True
            )
            folium.TileLayer("OpenStreetMap", name="OpenStreetMap", overlay=False, show=False).add_to(sat_map)
            folium.TileLayer(
                tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                attr="Tiles © Esri", name="Satellite Imagery", overlay=False, show=True
            ).add_to(sat_map)
            png = raster_png(layer_array, cmap_name, vmin, vmax)
            folium.raster_layers.ImageOverlay(
                image=png, bounds=[[south, west], [north, east]],
                opacity=0.72, name=layer_name, interactive=True, cross_origin=False,
                zindex=2
            ).add_to(sat_map)
            folium.GeoJson(
                gpd.GeoSeries([st.session_state["aoi"]], crs="EPSG:4326").__geo_interface__,
                name="User AOI", style_function=lambda feature: {
                    "color": "#00FFFF", "weight": 2, "fillOpacity": 0
                }
            ).add_to(sat_map)
            if crop_reference_points is not None and not crop_reference_points.empty:
                crop_tooltip = ["Description_clean", "Season_clean", "Date_clean"]
                crop_tooltip = [field for field in crop_tooltip if field in crop_reference_points.columns]
                # GeoJSON serialization cannot encode pandas Timestamp values.
                # Convert date/datetime attributes to ISO strings on a copy,
                # preserving the original GeoDataFrame for analysis and exports.
                crop_reference_geojson = crop_reference_points.copy()
                for column in crop_reference_geojson.columns:
                    if column == "geometry":
                        continue
                    if pd.api.types.is_datetime64_any_dtype(crop_reference_geojson[column]):
                        crop_reference_geojson[column] = crop_reference_geojson[column].dt.strftime("%Y-%m-%d")
                    elif crop_reference_geojson[column].dtype == "object":
                        crop_reference_geojson[column] = crop_reference_geojson[column].map(
                            lambda value: value.isoformat()
                            if isinstance(value, (pd.Timestamp, __import__("datetime").date, __import__("datetime").datetime))
                            else value
                        )

                folium.GeoJson(
                    crop_reference_geojson.to_json(),
                    name="Survey crop observations (reference)",
                    marker=folium.CircleMarker(radius=4, color="#111111", weight=1,
                                               fill=True, fill_color="#FFD54F", fill_opacity=0.9),
                    tooltip=folium.GeoJsonTooltip(fields=crop_tooltip,
                                                  aliases=["Survey crop:", "Season:", "Survey date:"][:len(crop_tooltip)])
                ).add_to(sat_map)
            if layer_name == "NDVI":
                legend_html = (
                    '<div style="position:fixed;bottom:25px;right:18px;z-index:9999;'
                    'background:white;padding:10px;border:1px solid #555;border-radius:5px;'
                    'font:12px Arial;color:#222;">'
                    '<b>NDVI</b><br>Low / sparse: &lt; 0.20<br>Moderate: 0.20–0.39<br>'
                    'Good: 0.40–0.59<br>High: ≥ 0.60<br>Yellow points: survey crop references</div>'
                )
            elif layer_name == "EVI":
                legend_html = (
                    '<div style="position:fixed;bottom:25px;right:18px;z-index:9999;'
                    'background:white;padding:10px;border:1px solid #555;border-radius:5px;'
                    'font:12px Arial;color:#222;"><b>EVI</b><br>Continuous index values<br>Lower values indicate less green vegetation<br>Yellow points: survey crop references</div>'
                )
            else:
                legend_html = (
                    '<div style="position:fixed;bottom:25px;right:18px;z-index:9999;'
                    'background:white;padding:10px;border:1px solid #555;border-radius:5px;'
                    'font:12px Arial;color:#222;"><b>Vegetation health (NDVI proxy)</b><br>'
                    '1 — Low (&lt;0.20)<br>2 — Moderate (0.20–0.39)<br>'
                    '3 — Good (0.40–0.59)<br>4 — High (≥0.60)<br>Yellow points: survey crop references</div>'
                )
            sat_map.get_root().html.add_child(folium.Element(legend_html))
            folium.LayerControl(collapsed=False).add_to(sat_map)
            st_folium(sat_map, height=560, use_container_width=True, key=f"satellite_map_{layer_name}")

    st.subheader("Monthly Vegetation Index Trends")
    import plotly.express as px
    monthly_valid = sat_result["monthly"].dropna(subset=["mean_ndvi", "mean_evi"])
    if not monthly_valid.empty:
        monthly_long = monthly_valid.melt(
            id_vars=["month", "month_number"],
            value_vars=["mean_ndvi", "mean_evi"],
            var_name="index", value_name="mean_value"
        )
        monthly_long["index"] = monthly_long["index"].map({"mean_ndvi": "NDVI", "mean_evi": "EVI"})
        trend = px.line(
            monthly_long.sort_values("month_number"), x="month", y="mean_value",
            color="index", markers=True, title="AOI mean NDVI and EVI by month",
            labels={"month": "Month", "mean_value": "Mean index", "index": "Index"}
        )
        trend.update_layout(height=400)
        st.plotly_chart(trend, use_container_width=True)
    else:
        st.info("No monthly observations were available for the selected year and AOI.")

    st.subheader("Vegetation Health Area Statistics")
    st.dataframe(
        sat_result["health_stats"].style.format({"area_ha": "{:,.2f}", "area_percent": "{:.2f}%"}),
        use_container_width=True, hide_index=True
    )
    health_chart = px.bar(
        sat_result["health_stats"], x="health_class", y="area_ha",
        color="health_class", title="AOI area by indicative vegetation-health class",
        labels={"health_class": "NDVI health class", "area_ha": "Area (ha)"}
    )
    health_chart.update_layout(showlegend=False, height=380)
    st.plotly_chart(health_chart, use_container_width=True)

    # Survey crop labels are displayed as reference observations, not as current-year satellite classifications.
    st.subheader("Crop Types Observed in the AOI — Ground-Truth Reference")
    if crop_reference_all is not None:
        if not crop_reference_all.empty:
            crop_counts = (
                crop_reference_all.groupby("Description_clean").size().reset_index(name="ground_truth_samples")
                .sort_values("ground_truth_samples", ascending=False)
            )
            st.caption("These are survey crop labels and sample counts from the supplied 2022–2023 dataset. They are not automatically inferred from the selected year's Sentinel-2 image.")
            crop_counts = crop_counts.rename(columns={"Description_clean": "crop_type"})
            st.dataframe(crop_counts, use_container_width=True, hide_index=True)
            crop_chart = px.bar(
                crop_counts.head(20), x="crop_type", y="ground_truth_samples",
                title="Top crop types by ground-truth sample count in AOI",
                labels={"crop_type": "Survey crop type", "ground_truth_samples": "Sample count"}
            )
            crop_chart.update_layout(xaxis_tickangle=-45, height=420)
            st.plotly_chart(crop_chart, use_container_width=True)
        else:
            st.info("No crop ground-truth observations intersect this AOI.")
    else:
        st.info("No ground-truth GeoPackage is available in this deployment. Add the private dataset locally to enable survey crop-reference summaries.")

    st.subheader("Download Satellite Outputs")
    downloads = [
        ("NDVI median GeoTIFF", sat_result["ndvi_path"], "image/tiff"),
        ("EVI median GeoTIFF", sat_result["evi_path"], "image/tiff"),
        ("Vegetation health GeoTIFF", sat_result["health_path"], "image/tiff"),
        ("Monthly NDVI/EVI CSV", sat_result["monthly_path"], "text/csv"),
        ("Vegetation health area CSV", sat_result["stats_path"], "text/csv"),
    ]
    dl_cols = st.columns(5)
    for col, (label, path, mime) in zip(dl_cols, downloads):
        with col:
            st.download_button(
                label, data=Path(path).read_bytes(), file_name=Path(path).name,
                mime=mime, use_container_width=True
            )

    st.warning(
        "Scientific interpretation: NDVI/EVI measure vegetation greenness/condition, not crop identity. "
        "Health classes use indicative NDVI thresholds and are not crop-specific calibrated stress diagnoses. "
        "Crop names and sample counts above come from the 2022–2023 field survey. Crop-specific area estimates "
        "require a separately trained and validated satellite crop-classification model with field-level reference data."
    )

st.divider()
st.caption("Pakistan Crop Intelligence | Version 2.1 | Ground-truth GIS + Sentinel-2 crop health + supervised crop mapping")


# ---------------------------------------------------------------------
# VERSION 2.2: SEPARATE RABI AND KHARIF CROP CLASSIFICATION
# ---------------------------------------------------------------------
st.divider()
st.header("🌾 Seasonal Crop-Type Mapping | Random Forest")
st.caption(
    "The application trains two independent models for the selected AOI: one using Rabi survey labels and one using Kharif survey labels. "
    "Each season receives its own predicted crop map, crop-area statistics, graph and validation report."
)
st.warning(
    "Training labels are from the 2023 survey, so this initial model is restricted to 2023 imagery. "
    "The two models use only their matching Season_clean observations. Spectral predictors use the available quarterly 2023 Sentinel-2 composites. "
    "Predicted areas are pixel-based model estimates, not surveyed field-boundary areas."
)
if aoi is None:
    st.info("Draw or upload an AOI above to enable Rabi and Kharif crop classification.")
elif not GROUND_TRUTH_FILE.exists():
    st.warning("Add your private ground_truth_clean.gpkg to data/processed before training the seasonal crop models.")
else:
    mlc1, mlc2 = st.columns(2)
    with mlc1:
        ml_year = st.selectbox("Crop model imagery year", [2023], key="ml_year_seasonal")
    with mlc2:
        ml_cloud = st.slider("Maximum cloud cover for crop model (%)", 0, 80, 30, 5, key="ml_cloud_seasonal")
    st.caption(
        "The common Sentinel-2 feature stack is retrieved once for efficiency. Rabi training uses only Rabi-labelled survey records; "
        "Kharif training uses only Kharif-labelled records. Each model is validated separately using district-held-out samples."
    )
    if st.button("🧠 Train Rabi + Kharif models and generate both maps", type="primary", use_container_width=True, key="run_crop_ml_seasonal"):
        try:
            ml_id = st.secrets["copernicus"]["client_id"]
            ml_secret = st.secrets["copernicus"]["client_secret"]
            with st.spinner("Retrieving Sentinel-2 composites once, then training and validating separate Rabi and Kharif Random Forest models..."):
                ml_result = run_aoi_crop_classification(
                    st.session_state["aoi"], int(ml_year), int(ml_cloud),
                    str(ml_id), str(ml_secret), str(GROUND_TRUTH_FILE),
                    OUTPUT_DIR / "crop_classification"
                )
            st.session_state["crop_ml_result"] = ml_result
            st.success("Seasonal crop classification completed. Rabi and Kharif results are available below.")
        except Exception as exc:
            st.error("Seasonal crop classification failed: " + str(exc))

    seasonal_result = st.session_state.get("crop_ml_result")
    if seasonal_result is not None and "seasons" in seasonal_result:
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        import plotly.express as px

        season_results = seasonal_result["seasons"]
        season_errors = seasonal_result.get("errors", {})
        all_labels = sorted({label for item in season_results.values() for label in item["class_lookup"].values()})
        palette = plt.get_cmap("tab20", max(1, len(all_labels)))
        label_colors = {label: palette(i) for i, label in enumerate(all_labels)}

        st.subheader(f"Predicted Seasonal Crop Maps — {seasonal_result['year']}")
        map_cols = st.columns(2)
        for col, season in zip(map_cols, ("Rabi", "Kharif")):
            with col:
                st.markdown(f"#### {season} Crop Map")
                if season not in season_results:
                    st.error(f"{season} model unavailable: {season_errors.get(season, 'No result was generated.')}")
                    continue
                item = season_results[season]
                ids = sorted(item["class_lookup"])
                colors = [label_colors[item["class_lookup"][cid]] for cid in ids]
                fig, ax = plt.subplots(figsize=(8, 6))
                masked = np.ma.masked_where(item["class_map"] == 0, item["class_map"])
                ax.imshow(masked, cmap=ListedColormap(colors), interpolation="nearest", vmin=0.5, vmax=len(ids) + 0.5)
                handles = [
                    plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=label_colors[item["class_lookup"][cid]],
                               markersize=8, label=item["class_lookup"][cid]) for cid in ids
                ]
                ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), title=f"{season} crop types", fontsize=7)
                ax.set_title(f"{season} Random Forest Classification — {seasonal_result['year']}")
                ax.set_axis_off()
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
                st.caption(f"Training samples: {item['training_points']:,} | Classes: {item['classes']} | Pixel size: {item['resolution_m']:.1f} m")

        st.divider()
        st.subheader("Season-wise Model Validation")
        validation_cols = st.columns(2)
        for col, season in zip(validation_cols, ("Rabi", "Kharif")):
            with col:
                st.markdown(f"#### {season} validation")
                if season not in season_results:
                    st.warning(season_errors.get(season, "No model result."))
                    continue
                item = season_results[season]
                met = item["metrics"]
                a, b = st.columns(2)
                a.metric("Accuracy", f"{met['accuracy'] * 100:.1f}%")
                b.metric("Balanced accuracy", f"{met['balanced_accuracy'] * 100:.1f}%")
                c, d = st.columns(2)
                c.metric("Macro F1", f"{met['macro_f1']:.3f}")
                d.metric("Validation samples", f"{met['validation_points']:,}")
                st.caption("Held-out districts: " + ", ".join(met["validation_districts"]))

        st.divider()
        st.subheader("Season-wise Crop Area Statistics")
        stat_cols = st.columns(2)
        for col, season in zip(stat_cols, ("Rabi", "Kharif")):
            with col:
                st.markdown(f"#### {season} crop area")
                if season not in season_results:
                    st.info(f"{season} statistics unavailable.")
                    continue
                item = season_results[season]
                st.dataframe(
                    item["stats"].style.format({"area_ha": "{:,.2f}", "area_percent": "{:.2f}%"}),
                    use_container_width=True, hide_index=True
                )
                chart = px.bar(
                    item["stats"].head(20), x="crop_type", y="area_ha", color="crop_type",
                    title=f"{season} predicted crop area by class",
                    labels={"crop_type": "Predicted crop type", "area_ha": "Area (ha)"}
                )
                chart.update_layout(xaxis_tickangle=-45, height=420, showlegend=False)
                st.plotly_chart(chart, use_container_width=True)

        st.divider()
        st.subheader("Download Seasonal Outputs")
        for season in ("Rabi", "Kharif"):
            if season not in season_results:
                continue
            item = season_results[season]
            st.markdown(f"**{season} outputs**")
            dl1, dl2, dl3, dl4 = st.columns(4)
            downloads = [
                ("Crop map GeoTIFF", item["class_path"], "image/tiff"),
                ("Confidence GeoTIFF", item["confidence_path"], "image/tiff"),
                ("Area statistics CSV", item["stats_path"], "text/csv"),
                ("Validation JSON", item["metrics_path"], "application/json")
            ]
            for target, (label, path, mime) in zip((dl1, dl2, dl3, dl4), downloads):
                with target:
                    st.download_button(
                        label, data=Path(path).read_bytes(), file_name=Path(path).name,
                        mime=mime, use_container_width=True, key=f"download_{season}_{label.replace(' ', '_')}"
                    )
        st.warning(
            "Interpretation: Rabi and Kharif are trained independently from their matching survey season labels. "
            "The predictors include quarterly reflectance composites across 2023 to capture annual crop phenology. "
            "Area estimates are classified pixel areas inside the AOI, not field-surveyed boundaries. "
            "Validation is district-held-out within the selected AOI and should not be assumed to transfer to other regions or years."
        )

st.divider()
st.caption("Pakistan Crop Intelligence | Version 2.2 | Ground-truth GIS + Sentinel-2 crop health + separate Rabi/Kharif crop mapping")
