"""Phase 4 interactive Streamlit dashboard combining traffic, weather, transit, and network views."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import pydeck as pdk
from pyvis.network import Network
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from sklearn.cluster import DBSCAN
from sklearn.neighbors import KernelDensity
import streamlit as st
import streamlit.components.v1 as components


ROOT = Path(__file__).resolve().parents[1]
INTEGRATED_CSV = ROOT / "scraped_data" / "final_integrated_traffic_dataset.csv"
BTS_RAW_CSV = ROOT / "scraped_data" / "scraped_bts_raw.csv"
SPATIAL_CSV = ROOT / "scraped_data" / "cctv_spatial_features.csv"
CAMERA_SUMMARY_CSV = ROOT / "insight" / "results" / "traffic_by_camera.csv"

EARTH_RADIUS_KM = 6371.0
MAX_BTS_HUB_DIST_M = 1000.0
MIN_DIST_FOR_WEIGHT_KM = 0.1

BASE_MAP_STYLES = {
    "Dark": getattr(pdk.map_styles, "CARTO_DARK", "dark"),
    "Light": getattr(pdk.map_styles, "CARTO_LIGHT", "light"),
    "Road": getattr(pdk.map_styles, "CARTO_ROAD", "road"),
}

VEHICLE_CLASSES = ["car", "motorcycle", "pickup", "bus", "truck"]
VEHICLE_LABELS = {
    "car": "Car",
    "motorcycle": "Motorcycle",
    "pickup": "Pickup",
    "bus": "Bus",
    "truck": "Truck",
    "total": "Total",
}
VEHICLE_COLORS = {
    "Car": "#0072B2",
    "Motorcycle": "#E69F00",
    "Truck": "#009E73",
    "Bus": "#CC79A7",
    "Pickup": "#56B4E9",
}

BTS_LINE_DISPLAY = {
    "เส้นทางรถไฟฟ้าบีทีเอส สายสุขุมวิท (สีเขียวอ่อน)": "Sukhumvit Line (Light Green)",
    "เส้นทางรถไฟฟ้าบีทีเอส สายสีลม (สีเขียวเข้ม)": "Silom Line (Dark Green)",
    "เส้นทางรถไฟฟ้า สายสีทอง": "Gold Line",
    "Unknown": "Unknown",
}
BTS_LINE_RGBA = {
    "เส้นทางรถไฟฟ้าบีทีเอส สายสุขุมวิท (สีเขียวอ่อน)": [0, 158, 115, 220],
    "เส้นทางรถไฟฟ้าบีทีเอส สายสีลม (สีเขียวเข้ม)": [0, 114, 178, 220],
    "เส้นทางรถไฟฟ้า สายสีทอง": [230, 159, 0, 220],
}
DEFAULT_CAMERA_RGBA = [127, 127, 127, 220]
# Crisp white fill with dark slate border avoids all 12 cluster hues across Dark, Light, and Road maps
BTS_MARKER_RGBA = [255, 255, 255, 245]
BTS_MARKER_LINE_RGBA = [17, 24, 39, 255]
BTS_LEGEND_NOTE = " | White pins = BTS stations"

# 12 distinct color-blind-friendly RGB colors (Paul Tol qualitative palette)
CLUSTER_RGB_PALETTE = [
    [0, 119, 187],
    [238, 119, 51],
    [17, 119, 51],
    [204, 51, 17],
    [170, 68, 153],
    [68, 170, 153],
    [221, 204, 119],
    [136, 204, 238],
    [51, 34, 136],
    [204, 102, 119],
    [136, 34, 85],
    [153, 153, 51],
]
CLUSTER_HEX_PALETTE = [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in CLUSTER_RGB_PALETTE]
NOISE_RGBA = [150, 150, 150, 110]

# Blue-to-red gradient stops for KDE density [0.0 -> 1.0]
KDE_GRADIENT_STOPS = [
    (0.00, np.array([44, 123, 182], dtype=float)),
    (0.25, np.array([171, 217, 233], dtype=float)),
    (0.50, np.array([254, 224, 144], dtype=float)),
    (0.75, np.array([244, 109, 67], dtype=float)),
    (1.00, np.array([215, 25, 28], dtype=float)),
]

TOOLTIP_STYLE = {
    "backgroundColor": "rgba(255, 255, 255, 0.96)",
    "color": "#111111",
    "fontFamily": "system-ui, -apple-system, sans-serif",
    "fontSize": "12px",
    "padding": "8px 10px",
    "borderRadius": "6px",
    "border": "1px solid #cccccc",
}


def _parse_bool_series(values: pd.Series) -> pd.Series:
    """Convert mixed CSV boolean spellings to strict True/False booleans."""
    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False).astype(bool)
    normalized = values.astype("string").str.strip().str.lower()
    return normalized.isin({"true", "1", "1.0", "yes"})


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two lat/lon points."""
    phi1, lam1, phi2, lam2 = map(math.radians, (lat1, lon1, lat2, lon2))
    dphi = phi2 - phi1
    dlam = lam2 - lam1
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def _interpolate_kde_rgb(value: float) -> list[int]:
    """Map normalized [0, 1] density onto a blue-to-red RGBA gradient."""
    val = float(np.clip(value, 0.0, 1.0))
    for idx in range(len(KDE_GRADIENT_STOPS) - 1):
        t0, c0 = KDE_GRADIENT_STOPS[idx]
        t1, c1 = KDE_GRADIENT_STOPS[idx + 1]
        if t0 <= val <= t1:
            alpha = (val - t0) / (t1 - t0) if t1 > t0 else 0.0
            rgb = np.round((1.0 - alpha) * c0 + alpha * c1).astype(int)
            return [int(rgb[0]), int(rgb[1]), int(rgb[2]), 225]
    last_rgb = KDE_GRADIENT_STOPS[-1][1].astype(int)
    return [int(last_rgb[0]), int(last_rgb[1]), int(last_rgb[2]), 225]


@st.cache_data(show_spinner="Loading BTS station coordinates...")
def load_bts_stations() -> pd.DataFrame:
    """Load BTS station metadata and coordinates from scraped_bts_raw.csv."""
    bts = pd.read_csv(
        BTS_RAW_CSV,
        usecols=["idstation", "name", "btsline", "dname", "lat", "lng"],
    )
    bts["idstation"] = bts["idstation"].astype(str).str.strip()
    bts["name"] = bts["name"].fillna("Unknown").astype(str).str.strip()
    bts["btsline"] = bts["btsline"].fillna("Unknown").astype(str).str.strip()
    bts["dname"] = bts["dname"].fillna("N/A").astype(str).str.strip()
    bts["lat"] = pd.to_numeric(bts["lat"], errors="coerce")
    bts["lng"] = pd.to_numeric(bts["lng"], errors="coerce")
    bts = bts.dropna(subset=["lat", "lng"]).copy()
    bts["bts_line_label"] = bts["btsline"].map(lambda x: BTS_LINE_DISPLAY.get(x, x))
    bts["position"] = [
        [float(lng), float(lat)] for lng, lat in zip(bts["lng"], bts["lat"])
    ]
    bts["fill_color"] = [BTS_MARKER_RGBA for _ in range(len(bts))]
    bts["tooltip_title"] = [
        f"BTS Station {sid} — {name}" for sid, name in zip(bts["idstation"], bts["name"])
    ]
    bts["tooltip_line1"] = [f"Line: {lbl}" for lbl in bts["bts_line_label"]]
    bts["tooltip_line2"] = [f"District: {d}" for d in bts["dname"]]
    bts["tooltip_line3"] = "Transit Station Landmark"
    return bts


@st.cache_data(show_spinner="Loading camera spatial metadata...")
def load_camera_nodes() -> pd.DataFrame:
    """Load 100 cameras merged with coordinates from cctv_spatial_features.csv."""
    cam_df = pd.read_csv(CAMERA_SUMMARY_CSV)
    spatial_df = pd.read_csv(
        SPATIAL_CSV,
        usecols=["camera_id", "location_en", "latitude", "longitude"],
    )
    merged = cam_df.merge(spatial_df, on="camera_id", how="inner", validate="one_to_one")
    merged["camera_id"] = pd.to_numeric(merged["camera_id"], errors="coerce").astype(int)
    merged["latitude"] = pd.to_numeric(merged["latitude"], errors="coerce")
    merged["longitude"] = pd.to_numeric(merged["longitude"], errors="coerce")
    merged["mean_vehicles"] = pd.to_numeric(merged["mean_vehicles"], errors="coerce")
    merged["nearest_bts_dist_m"] = pd.to_numeric(merged["nearest_bts_dist_m"], errors="coerce")
    merged["unique_bus_routes_300m"] = pd.to_numeric(
        merged["unique_bus_routes_300m"], errors="coerce"
    ).fillna(0)
    merged = merged.dropna(subset=["latitude", "longitude", "mean_vehicles"]).copy()

    station_col = "bts_station" if "bts_station" in merged.columns else "nearest_bts_station"
    merged["bts_station_id"] = merged[station_col].fillna("Unknown").astype(str).str.strip()
    for col in ["location_en", "bts_station_name", "bts_line"]:
        merged[col] = merged[col].fillna("N/A").astype(str)
    return merged.sort_values("camera_id").reset_index(drop=True)


@st.cache_data(show_spinner="Loading integrated Bangkok traffic dataset...")
def load_traffic_events() -> pd.DataFrame:
    """Load only filter/aggregation columns from final_integrated_traffic_dataset.csv."""
    bts_df = load_bts_stations()
    usecols = [
        "camera_id",
        "timestamp",
        "car",
        "pickup",
        "motorcycle",
        "bus",
        "truck",
        "total",
        "is_raining",
        "location_en",
        "latitude",
        "longitude",
        "nearest_bts_station",
        "nearest_bts_dist_m",
        "unique_bus_routes_300m",
    ]
    df = pd.read_csv(INTEGRATED_CSV, usecols=usecols, low_memory=False)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    for col in [*VEHICLE_CLASSES, "total", "latitude", "longitude", "nearest_bts_dist_m", "unique_bus_routes_300m"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["camera_id", "timestamp", "latitude", "longitude", *VEHICLE_CLASSES, "total"]).copy()
    df = df.loc[df[[*VEHICLE_CLASSES, "total"]].ge(0).all(axis=1)].copy()

    df["camera_id"] = df["camera_id"].astype("int32")
    df["hour"] = df["timestamp"].dt.hour.astype("int16")
    df["is_raining_bool"] = _parse_bool_series(df["is_raining"])
    df["rain_status"] = np.where(df["is_raining_bool"], "Rain Only", "No Rain")

    df["nearest_bts_station"] = (
        df["nearest_bts_station"].fillna("Unknown").astype(str).str.strip()
    )
    station_to_line = dict(zip(bts_df["idstation"], bts_df["btsline"]))
    station_to_name = dict(zip(bts_df["idstation"], bts_df["name"]))

    df["bts_line"] = df["nearest_bts_station"].map(station_to_line).fillna("Unknown")
    df["bts_station_name"] = df["nearest_bts_station"].map(station_to_name).fillna("Unknown")
    df["bts_line_label"] = df["bts_line"].map(lambda x: BTS_LINE_DISPLAY.get(x, x))
    df["location_en"] = df["location_en"].fillna("N/A").astype(str)
    df["bts_proximity"] = np.where(
        df["nearest_bts_dist_m"] < 500.0,
        "Near BTS (< 500 m)",
        "Farther from BTS (≥ 500 m)",
    )
    return df


def _safe_spearman(x: pd.Series, y: pd.Series) -> float | None:
    """Compute Spearman rho safely, returning None when sample size or variance is insufficient."""
    pair = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(pair) < 3 or pair["x"].nunique() < 2 or pair["y"].nunique() < 2:
        return None
    return float(pair["x"].corr(pair["y"], method="spearman"))


def _filter_events(
    df: pd.DataFrame,
    *,
    rain_mode: str | None,
    hour_range: tuple[int, int] | None,
    selected_lines: list[str],
    max_bts_dist: float | None,
    min_bus_routes: int,
) -> pd.DataFrame:
    """Apply active sidebar filters cleanly without mutating cached data."""
    mask = pd.Series(True, index=df.index)
    if rain_mode == "Rain Only":
        mask &= df["is_raining_bool"]
    elif rain_mode == "No Rain":
        mask &= ~df["is_raining_bool"]

    if hour_range is not None:
        mask &= df["hour"].between(hour_range[0], hour_range[1])

    if selected_lines:
        mask &= df["bts_line"].isin(selected_lines)
    else:
        mask &= False

    if max_bts_dist is not None:
        mask &= df["nearest_bts_dist_m"] <= float(max_bts_dist)

    if min_bus_routes > 0:
        mask &= df["unique_bus_routes_300m"] >= int(min_bus_routes)

    return df.loc[mask]


def _aggregate_filtered_cameras(filtered_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate filtered observations to per-camera rows with [longitude, latitude] coords."""
    agg = (
        filtered_df.groupby("camera_id", as_index=False)
        .agg(
            image_count=("total", "size"),
            mean_vehicles=("total", "mean"),
            mean_car=("car", "mean"),
            mean_motorcycle=("motorcycle", "mean"),
            location_en=("location_en", "first"),
            latitude=("latitude", "first"),
            longitude=("longitude", "first"),
            bts_line=("bts_line", "first"),
            bts_line_label=("bts_line_label", "first"),
            bts_station_name=("bts_station_name", "first"),
            nearest_bts_dist_m=("nearest_bts_dist_m", "first"),
            unique_bus_routes_300m=("unique_bus_routes_300m", "first"),
        )
    )
    agg["mean_vehicles_round"] = agg["mean_vehicles"].round(2)
    agg["radius_m"] = np.sqrt(agg["mean_vehicles"]) * 85.0
    agg["position"] = [
        [float(lon), float(lat)] for lon, lat in zip(agg["longitude"], agg["latitude"])
    ]
    agg["bts_fill_color"] = agg["bts_line"].map(
        lambda line: BTS_LINE_RGBA.get(line, DEFAULT_CAMERA_RGBA)
    )
    agg["tooltip_title"] = [
        f"Camera {int(cid)} — {loc}"
        for cid, loc in zip(agg["camera_id"], agg["location_en"])
    ]
    agg["tooltip_line1"] = [
        f"Nearest BTS: {st_name} ({line_lbl})"
        for st_name, line_lbl in zip(agg["bts_station_name"], agg["bts_line_label"])
    ]
    agg["tooltip_line2"] = [
        f"Mean Vehicles: {mv:.2f} veh/img | Bus Routes (300m): {int(br) if pd.notna(br) else 0}"
        for mv, br in zip(agg["mean_vehicles_round"], agg["unique_bus_routes_300m"])
    ]
    agg["tooltip_line3"] = [
        f"Dist to BTS: {f'{dist:,.0f} m' if pd.notna(dist) else 'N/A'} | Images: {int(n):,}"
        for dist, n in zip(agg["nearest_bts_dist_m"], agg["image_count"])
    ]
    return agg


def _compute_view_state(df: pd.DataFrame, pitch: float = 0.0) -> pdk.ViewState:
    """Create PyDeck ViewState centered on median (latitude, longitude)."""
    lat_med = float(df["latitude"].median())
    lon_med = float(df["longitude"].median())
    zoom = 13.5 if len(df) == 1 else 11.6
    return pdk.ViewState(latitude=lat_med, longitude=lon_med, zoom=zoom, pitch=pitch)


def _render_map_column(deck: pdk.Deck, caption: str) -> None:
    """Render a centered PyDeck chart (76% width, 580px height) with its caption below."""
    _, map_col, _ = st.columns([0.12, 0.76, 0.12])
    with map_col:
        st.pydeck_chart(deck, use_container_width=True, height=580)
        st.caption(caption)


def _top_busiest_cameras_df(cam_df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Return top N filtered cameras ranked by mean_vehicles descending."""
    return (
        cam_df.sort_values(["mean_vehicles", "image_count"], ascending=[False, False])
        .head(n)[["camera_id", "location_en", "bts_station_name", "mean_vehicles_round", "image_count"]]
        .rename(columns={"mean_vehicles_round": "mean_vehicles"})
        .reset_index(drop=True)
    )


def _bts_overlay_layer(
    bts_df: pd.DataFrame,
    selected_lines: list[str],
    pickable: bool = True,
) -> pdk.Layer | None:
    """Build crisp white BTS landmark ScatterplotLayer filtered by selected BTS lines."""
    bts_filtered = bts_df.loc[bts_df["btsline"].isin(selected_lines)] if selected_lines else bts_df.iloc[0:0]
    if bts_filtered.empty:
        return None
    bts_records = bts_filtered[
        ["position", "tooltip_title", "tooltip_line1", "tooltip_line2", "tooltip_line3"]
    ].to_dict(orient="records")
    return pdk.Layer(
        "ScatterplotLayer",
        data=bts_records,
        id="bts-stations",
        get_position="position",
        get_radius=190,
        get_fill_color=BTS_MARKER_RGBA,
        get_line_color=BTS_MARKER_LINE_RGBA,
        line_width_min_pixels=2.2,
        stroked=True,
        radius_min_pixels=7,
        radius_max_pixels=14,
        pickable=pickable,
        auto_highlight=pickable,
    )


def _standard_deck_tooltip() -> dict[str, object]:
    """Return shared HTML tooltip config for multi-layer camera + BTS maps."""
    return {
        "html": (
            "<b>{tooltip_title}</b><br/>"
            "{tooltip_line1}<br/>"
            "{tooltip_line2}<br/>"
            "{tooltip_line3}"
        ),
        "style": TOOLTIP_STYLE,
    }


def _render_dbscan_subtab(
    cam_df: pd.DataFrame,
    bts_df: pd.DataFrame,
    selected_lines: list[str],
    overlay_bts: bool,
    base_map_style: str,
    eps_km: float,
    min_samples: int,
    num_top_clusters: int,
) -> None:
    """Render live Haversine DBSCAN clustering sub-tab in a 2-column map+stats layout."""
    work_df = cam_df.sort_values("camera_id").reset_index(drop=True).copy()
    coords_rad = np.radians(work_df[["latitude", "longitude"]].to_numpy(dtype=float))
    model = DBSCAN(eps=eps_km / EARTH_RADIUS_KM, min_samples=min_samples, metric="haversine")
    work_df["cluster"] = model.fit_predict(coords_rad).astype(int)

    cluster_counts = work_df.loc[work_df["cluster"] != -1, "cluster"].value_counts()
    top_cluster_ids = [int(cid) for cid in cluster_counts.head(num_top_clusters).index]
    cluster_palette = {
        cid: [*CLUSTER_RGB_PALETTE[idx % len(CLUSTER_RGB_PALETTE)], 225]
        for idx, cid in enumerate(top_cluster_ids)
    }

    work_df["is_top_cluster"] = work_df["cluster"].isin(top_cluster_ids)
    work_df["cluster_fill_color"] = work_df["cluster"].map(
        lambda cid: cluster_palette[cid] if cid in cluster_palette else NOISE_RGBA
    )
    work_df["cluster_label"] = work_df["cluster"].map(
        lambda cid: "Noise (-1)" if cid == -1 else f"Cluster {cid}"
    )
    work_df["tooltip_title"] = [
        f"{clbl} — Camera {int(cid)} ({loc})"
        for clbl, cid, loc in zip(work_df["cluster_label"], work_df["camera_id"], work_df["location_en"])
    ]

    if not top_cluster_ids:
        st.warning(
            "No DBSCAN clusters formed with the current filters and parameters "
            "(all visible cameras classified as noise -1). Try increasing eps (km) or lowering min_samples."
        )

    bg_df = work_df.loc[~work_df["is_top_cluster"]]
    fg_df = work_df.loc[work_df["is_top_cluster"]]
    cols = [
        "position",
        "radius_m",
        "cluster_fill_color",
        "tooltip_title",
        "tooltip_line1",
        "tooltip_line2",
        "tooltip_line3",
    ]

    layers: list[pdk.Layer] = []
    if not bg_df.empty:
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=bg_df[cols].to_dict(orient="records"),
                id="dbscan-background",
                get_position="position",
                get_radius=130,
                get_fill_color="cluster_fill_color",
                get_line_color=[130, 130, 130, 140],
                line_width_min_pixels=0.8,
                stroked=True,
                radius_min_pixels=4,
                radius_max_pixels=12,
                pickable=True,
                auto_highlight=True,
            )
        )
    if not fg_df.empty:
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=fg_df[cols].to_dict(orient="records"),
                id="dbscan-top-clusters",
                get_position="position",
                get_radius="radius_m",
                get_fill_color="cluster_fill_color",
                get_line_color=[255, 255, 255, 200] if base_map_style == BASE_MAP_STYLES["Dark"] else [20, 20, 20, 210],
                line_width_min_pixels=1.0,
                stroked=True,
                radius_min_pixels=6,
                radius_max_pixels=24,
                pickable=True,
                auto_highlight=True,
            )
        )
    if overlay_bts:
        bts_layer = _bts_overlay_layer(bts_df, selected_lines, pickable=True)
        if bts_layer is not None:
            layers.append(bts_layer)

    deck = pdk.Deck(
        layers=layers,
        initial_view_state=_compute_view_state(work_df, pitch=0.0),
        map_style=base_map_style,
        height=580,
        tooltip=_standard_deck_tooltip(),
    )

    noise_count = int((work_df["cluster"] == -1).sum())
    bts_note = BTS_LEGEND_NOTE if overlay_bts else ""
    map_caption = (
        f"DBSCAN(eps={eps_km:.1f} km, min_samples={min_samples}): "
        f"top {len(top_cluster_ids)}/{len(cluster_counts)} clusters colored; "
        f"{noise_count} noise (-1) in gray{bts_note}."
    )

    _render_map_column(deck, map_caption)

    st.markdown("**Cluster Summary (Active Filters)**")
    summary_rows = []
    for cid in cluster_counts.index:
        cid_int = int(cid)
        cdf = work_df.loc[work_df["cluster"] == cid_int]
        summary_rows.append(
            {
                "Cluster": f"Cluster {cid_int}",
                "Cameras": int(len(cdf)),
                "Mean Veh/Img": round(float(cdf["mean_vehicles"].mean()), 2),
                "Avg BTS Dist (m)": int(round(float(cdf["nearest_bts_dist_m"].mean()))),
            }
        )
    if noise_count > 0:
        ndf = work_df.loc[work_df["cluster"] == -1]
        summary_rows.append(
            {
                "Cluster": "Noise (-1)",
                "Cameras": int(len(ndf)),
                "Mean Veh/Img": round(float(ndf["mean_vehicles"].mean()), 2),
                "Avg BTS Dist (m)": int(round(float(ndf["nearest_bts_dist_m"].mean()))),
            }
        )
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    with st.expander("View Cluster Statistics", expanded=False):
        if not top_cluster_ids:
            st.info("No clusters formed under current parameters.")
        else:
            for cid in top_cluster_ids:
                cdf = work_df.loc[work_df["cluster"] == cid].sort_values("mean_vehicles", ascending=False)
                swatch = CLUSTER_HEX_PALETTE[top_cluster_ids.index(cid) % len(CLUSTER_HEX_PALETTE)]
                st.markdown(
                    f"**Cluster {cid}** <span style='display:inline-block;width:12px;height:12px;"
                    f"background:{swatch};border-radius:3px;border:1px solid #444;vertical-align:middle;'></span>",
                    unsafe_allow_html=True,
                )
                m1, m2, m3 = st.columns(3)
                m1.metric("Mean Vehicles", f"{cdf['mean_vehicles'].mean():.2f} / img")
                m2.metric("Active Cameras", f"{len(cdf)}")
                m3.metric("Avg BTS Dist (m)", f"{cdf['nearest_bts_dist_m'].mean():,.0f} m")

                stations_list = ", ".join(sorted(cdf["bts_station_name"].dropna().unique().tolist()))
                st.caption(f"Nearest BTS stations: {stations_list}")
                st.dataframe(
                    cdf[
                        [
                            "camera_id",
                            "location_en",
                            "bts_station_name",
                            "mean_vehicles_round",
                            "nearest_bts_dist_m",
                            "unique_bus_routes_300m",
                        ]
                    ].rename(columns={"mean_vehicles_round": "mean_vehicles"}).head(10),
                    use_container_width=True,
                    hide_index=True,
                )
                st.divider()


def _render_heatmap_subtab(
    cam_df: pd.DataFrame,
    bts_df: pd.DataFrame,
    selected_lines: list[str],
    overlay_bts: bool,
    base_map_style: str,
) -> None:
    """Render PyDeck HeatmapLayer weighted by mean_vehicles alongside Top 10 cameras."""
    cam_records = cam_df[
        [
            "position",
            "mean_vehicles",
            "radius_m",
            "bts_fill_color",
            "tooltip_title",
            "tooltip_line1",
            "tooltip_line2",
            "tooltip_line3",
        ]
    ].to_dict(orient="records")

    layers: list[pdk.Layer] = [
        pdk.Layer(
            "HeatmapLayer",
            data=cam_records,
            id="traffic-heatmap",
            get_position="position",
            get_weight="mean_vehicles",
            radius_pixels=48,
            intensity=1.2,
            threshold=0.05,
            opacity=0.6,
            color_range=[
                [255, 255, 178],
                [254, 204, 92],
                [253, 141, 60],
                [240, 59, 32],
                [189, 0, 38],
            ],
        ),
        pdk.Layer(
            "ScatterplotLayer",
            data=cam_records,
            id="traffic-cameras",
            get_position="position",
            get_radius="radius_m",
            get_fill_color="bts_fill_color",
            get_line_color=[255, 255, 255, 210] if base_map_style == BASE_MAP_STYLES["Dark"] else [20, 20, 20, 210],
            line_width_min_pixels=1.0,
            stroked=True,
            radius_min_pixels=5,
            radius_max_pixels=24,
            pickable=True,
            auto_highlight=True,
        ),
    ]
    if overlay_bts:
        bts_layer = _bts_overlay_layer(bts_df, selected_lines, pickable=True)
        if bts_layer is not None:
            layers.append(bts_layer)

    deck = pdk.Deck(
        layers=layers,
        initial_view_state=_compute_view_state(cam_df, pitch=0.0),
        map_style=base_map_style,
        height=580,
        tooltip=_standard_deck_tooltip(),
    )
    bts_note = BTS_LEGEND_NOTE if overlay_bts else ""
    map_caption = (
        f"Heatmap weighted by mean vehicles/image; circle color = nearest BTS line, "
        f"size = sqrt(mean vehicles){bts_note}."
    )

    _render_map_column(deck, map_caption)

    st.markdown("**Top 10 Busiest Cameras (Filtered)**")
    st.dataframe(
        _top_busiest_cameras_df(cam_df),
        hide_index=True,
        use_container_width=True,
    )


def _render_hexagon_subtab(
    cam_df: pd.DataFrame,
    bts_df: pd.DataFrame,
    selected_lines: list[str],
    overlay_bts: bool,
    base_map_style: str,
) -> None:
    """Render 3D PyDeck HexagonLayer showing CCTV camera density per 500 m bin."""
    hex_df = cam_df[["longitude", "latitude", "mean_vehicles"]].copy()
    layers: list[pdk.Layer] = [
        pdk.Layer(
            "HexagonLayer",
            data=hex_df,
            id="traffic-hexagons",
            get_position=["longitude", "latitude"],
            radius=500,
            elevation_scale=15,
            elevation_range=[0, 1000],
            coverage=0.85,
            extruded=True,
            pickable=True,
            auto_highlight=True,
            color_range=[
                [255, 255, 178],
                [254, 204, 92],
                [253, 141, 60],
                [240, 59, 32],
                [189, 0, 38],
            ],
        )
    ]
    if overlay_bts:
        bts_layer = _bts_overlay_layer(bts_df, selected_lines, pickable=False)
        if bts_layer is not None:
            layers.append(bts_layer)

    hex_tooltip = {
        "html": (
            "<b>Hexagon Bin (500 m radius)</b><br/>"
            "CCTV Cameras in Bin: {elevationValue}"
        ),
        "style": TOOLTIP_STYLE,
    }
    deck = pdk.Deck(
        layers=layers,
        initial_view_state=_compute_view_state(cam_df, pitch=40.0),
        map_style=base_map_style,
        height=580,
        tooltip=hex_tooltip,
    )
    bts_note = BTS_LEGEND_NOTE if overlay_bts else ""
    map_caption = f"3D 500 m hexagonal bins: height and color reflect CCTV camera density (pitch = 40°){bts_note}."

    _render_map_column(deck, map_caption)

    st.caption("Hexagon column height and color reflect CCTV camera density (camera count) within each 500 m bin.")
    st.markdown("**Top 10 Busiest Cameras (Filtered)**")
    st.dataframe(
        _top_busiest_cameras_df(cam_df),
        hide_index=True,
        use_container_width=True,
    )


def _render_kde_subtab(
    cam_df: pd.DataFrame,
    bts_df: pd.DataFrame,
    selected_lines: list[str],
    overlay_bts: bool,
    base_map_style: str,
    kde_bandwidth: float,
) -> None:
    """Fit live Gaussian KDE and render map alongside density KPIs and Top 10 table."""
    kde_df = cam_df.copy()
    coords_lat_lon = kde_df[["latitude", "longitude"]].to_numpy(dtype=float)

    kde = KernelDensity(bandwidth=kde_bandwidth, kernel="gaussian")
    kde.fit(coords_lat_lon)
    raw_density = np.exp(kde.score_samples(coords_lat_lon))

    d_min = float(np.min(raw_density))
    d_mean = float(np.mean(raw_density))
    d_max = float(np.max(raw_density))
    density_norm = (
        (raw_density - d_min) / (d_max - d_min)
        if d_max > d_min
        else np.zeros_like(raw_density)
    )

    kde_df["density"] = np.round(raw_density, 2)
    kde_df["density_norm"] = np.round(density_norm, 3)
    kde_df["fill_color"] = [_interpolate_kde_rgb(v) for v in density_norm]
    kde_df["kde_radius_m"] = 180.0 + 180.0 * density_norm
    kde_df["tooltip_title"] = [
        f"Camera {int(cid)} — {loc}"
        for cid, loc in zip(kde_df["camera_id"], kde_df["location_en"])
    ]
    kde_df["tooltip_line1"] = [
        f"KDE Density: {dens:.2f} (normalized: {norm:.3f})"
        for dens, norm in zip(kde_df["density"], kde_df["density_norm"])
    ]
    kde_df["tooltip_line2"] = [
        f"Mean Vehicles: {mv:.2f} veh/img | Nearest BTS: {st_name}"
        for mv, st_name in zip(kde_df["mean_vehicles_round"], kde_df["bts_station_name"])
    ]
    kde_df["tooltip_line3"] = f"Gaussian KDE bandwidth = {kde_bandwidth:.3f}°"

    layers: list[pdk.Layer] = [
        pdk.Layer(
            "ScatterplotLayer",
            data=kde_df[
                [
                    "position",
                    "kde_radius_m",
                    "fill_color",
                    "tooltip_title",
                    "tooltip_line1",
                    "tooltip_line2",
                    "tooltip_line3",
                ]
            ].to_dict(orient="records"),
            id="kde-density",
            get_position="position",
            get_radius="kde_radius_m",
            get_fill_color="fill_color",
            get_line_color=[255, 255, 255, 200] if base_map_style == BASE_MAP_STYLES["Dark"] else [25, 25, 25, 190],
            line_width_min_pixels=1.0,
            stroked=True,
            radius_min_pixels=6,
            radius_max_pixels=20,
            pickable=True,
            auto_highlight=True,
        )
    ]
    if overlay_bts:
        bts_layer = _bts_overlay_layer(bts_df, selected_lines, pickable=True)
        if bts_layer is not None:
            layers.append(bts_layer)

    deck = pdk.Deck(
        layers=layers,
        initial_view_state=_compute_view_state(kde_df, pitch=0.0),
        map_style=base_map_style,
        height=580,
        tooltip=_standard_deck_tooltip(),
    )
    bts_note = BTS_LEGEND_NOTE if overlay_bts else ""
    map_caption = (
        f"Gaussian KDE spatial density (bandwidth = {kde_bandwidth:.3f}°): "
        f"blue = sparse, red = dense camera cluster{bts_note}."
    )

    _render_map_column(deck, map_caption)

    m1, m2, m3 = st.columns(3)
    m1.metric("Min Density", f"{d_min:.2f}")
    m2.metric("Mean Density", f"{d_mean:.2f}")
    m3.metric("Max Density", f"{d_max:.2f}")

    with st.expander("View Highest Density Locations", expanded=False):
        top10 = (
            kde_df.sort_values("density", ascending=False)
            .head(10)
            .reset_index(drop=True)
        )
        top10.insert(0, "Rank", np.arange(1, len(top10) + 1))
        st.dataframe(
            top10[
                ["Rank", "camera_id", "location_en", "bts_station_name", "mean_vehicles_round", "density"]
            ].rename(columns={"mean_vehicles_round": "mean_vehicles"}),
            use_container_width=True,
            hide_index=True,
        )


def render_tab1_spatial(
    filtered_df: pd.DataFrame,
    baseline_mean_vehicles: float,
    bts_df: pd.DataFrame,
    selected_lines: list[str],
    overlay_bts: bool,
    base_map_style: str,
    eps_km: float,
    min_samples: int,
    num_top_clusters: int,
    kde_bandwidth: float,
) -> None:
    """Render Tab 1: live KPIs and 4 inner spatial analysis sub-tabs."""
    st.subheader("Bangkok CCTV Traffic × Transit Spatial Explorer")
    if filtered_df.empty:
        st.warning("No CCTV images match the current sidebar filters. Try widening your filter criteria.")
        return

    cam_df = _aggregate_filtered_cameras(filtered_df)
    total_images = len(filtered_df)
    mean_veh = float(filtered_df["total"].mean())
    delta_veh = mean_veh - baseline_mean_vehicles
    active_cameras = int(cam_df["camera_id"].nunique())

    total_detected = float(filtered_df["total"].sum())
    car_share = (float(filtered_df["car"].sum()) / total_detected * 100.0) if total_detected > 0 else 0.0
    moto_share = (float(filtered_df["motorcycle"].sum()) / total_detected * 100.0) if total_detected > 0 else 0.0

    rho_bus = _safe_spearman(cam_df["mean_vehicles"], cam_df["unique_bus_routes_300m"])
    rho_bts = _safe_spearman(cam_df["mean_vehicles"], cam_df["nearest_bts_dist_m"])

    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        "Mean Vehicles / Image",
        f"{mean_veh:.2f}",
        delta=f"{delta_veh:+.2f} vs. baseline ({baseline_mean_vehicles:.2f})",
    )
    col2.metric(
        "Active CCTV Cameras",
        f"{active_cameras} / 100",
        delta=f"{total_images:,} images",
        delta_color="off",
    )
    col3.metric(
        "Car vs. Motorcycle Share",
        f"{car_share:.1f}% | {moto_share:.1f}%",
        delta="share of all detected vehicles",
        delta_color="off",
    )
    col4.metric(
        "Spearman rho (Traffic vs. Bus Routes)",
        f"{rho_bus:+.3f}" if rho_bus is not None else "N/A",
        delta=(
            f"vs. BTS distance: {rho_bts:+.3f}"
            if rho_bts is not None
            else "needs >= 3 distinct cameras"
        ),
        delta_color="off",
    )

    sub_dbscan, sub_heat, sub_hex, sub_kde = st.tabs(
        ["DBSCAN Clusters", "Traffic Heatmap", "3D Hexagon Map", "KDE Density"]
    )
    with sub_dbscan:
        _render_dbscan_subtab(
            cam_df=cam_df,
            bts_df=bts_df,
            selected_lines=selected_lines,
            overlay_bts=overlay_bts,
            base_map_style=base_map_style,
            eps_km=eps_km,
            min_samples=min_samples,
            num_top_clusters=num_top_clusters,
        )
    with sub_heat:
        _render_heatmap_subtab(
            cam_df=cam_df,
            bts_df=bts_df,
            selected_lines=selected_lines,
            overlay_bts=overlay_bts,
            base_map_style=base_map_style,
        )
    with sub_hex:
        _render_hexagon_subtab(
            cam_df=cam_df,
            bts_df=bts_df,
            selected_lines=selected_lines,
            overlay_bts=overlay_bts,
            base_map_style=base_map_style,
        )
    with sub_kde:
        _render_kde_subtab(
            cam_df=cam_df,
            bts_df=bts_df,
            selected_lines=selected_lines,
            overlay_bts=overlay_bts,
            base_map_style=base_map_style,
            kde_bandwidth=kde_bandwidth,
        )


def render_tab2_rain_transit(
    events_df: pd.DataFrame,
    hour_range: tuple[int, int],
    selected_lines: list[str],
    min_bus_routes: int,
) -> None:
    """Render Tab 2: Rain x BTS proximity overlapping density & vehicle composition."""
    st.subheader("Rain × Transit Overlap Analysis")
    st.caption(
        "Compares No Rain vs. Rain Only across BTS proximity (< 500 m vs. ≥ 500 m) "
        "using active Hour, BTS Line, and Bus Route filters."
    )

    tab2_df = _filter_events(
        events_df,
        rain_mode=None,
        hour_range=hour_range,
        selected_lines=selected_lines,
        max_bts_dist=None,
        min_bus_routes=min_bus_routes,
    )
    if tab2_df.empty:
        st.warning("No observations match the active Hour, BTS Line, and Bus Route filters.")
        return

    hist_fig = px.histogram(
        tab2_df,
        x="total",
        color="rain_status",
        facet_col="bts_proximity",
        barmode="overlay",
        opacity=0.6,
        histnorm="probability density",
        nbins=35,
        category_orders={
            "rain_status": ["No Rain", "Rain Only"],
            "bts_proximity": ["Near BTS (< 500 m)", "Farther from BTS (≥ 500 m)"],
        },
        color_discrete_map={"No Rain": "#E69F00", "Rain Only": "#0072B2"},
        labels={
            "total": "Total Detected Vehicles (vehicles / image)",
            "rain_status": "Weather Condition",
            "bts_proximity": "BTS Proximity",
        },
        title="Rainy Intervals Shift Traffic Density Rightward, Especially Farther From BTS (< 500 m vs. ≥ 500 m)",
        template="plotly_white",
    )
    hist_fig.for_each_annotation(lambda ann: ann.update(text=ann.text.split("=", 1)[-1]))
    hist_fig.update_yaxes(title_text="Probability Density")
    hist_fig.update_layout(height=420, legend_title_text="Weather Condition")
    st.plotly_chart(hist_fig, use_container_width=True)

    if tab2_df["rain_status"].nunique() < 2:
        st.warning("Only one weather condition is present under the current filters; Rain vs. No Rain comparison is partial.")

    comp_df = (
        tab2_df.groupby("rain_status", as_index=False)[[*VEHICLE_CLASSES, "total"]]
        .mean()
    )
    melted = comp_df.melt(
        id_vars=["rain_status"],
        value_vars=VEHICLE_CLASSES,
        var_name="raw_class",
        value_name="mean_count",
    )
    melted["vehicle_class"] = melted["raw_class"].map(VEHICLE_LABELS)

    col_chart, col_table = st.columns([1.35, 1.0])
    with col_chart:
        bar_fig = px.bar(
            melted,
            x="vehicle_class",
            y="mean_count",
            color="rain_status",
            barmode="group",
            category_orders={
                "vehicle_class": [VEHICLE_LABELS[v] for v in VEHICLE_CLASSES],
                "rain_status": ["No Rain", "Rain Only"],
            },
            color_discrete_map={"No Rain": "#E69F00", "Rain Only": "#0072B2"},
            labels={
                "vehicle_class": "Vehicle Class",
                "mean_count": "Mean Count (vehicles / image)",
                "rain_status": "Weather Condition",
            },
            title="Vehicle Class Mean Counts: No Rain vs. Rain Only",
            template="plotly_white",
        )
        bar_fig.update_layout(height=380, legend_title_text="Weather Condition")
        st.plotly_chart(bar_fig, use_container_width=True)

    with col_table:
        st.markdown("**Mean Vehicles & Rain Shift Summary**")
        indexed = comp_df.set_index("rain_status")
        summary_rows = []
        for col in [*VEHICLE_CLASSES, "total"]:
            dry_val = float(indexed.loc["No Rain", col]) if "No Rain" in indexed.index else np.nan
            rain_val = float(indexed.loc["Rain Only", col]) if "Rain Only" in indexed.index else np.nan
            diff_val = rain_val - dry_val if pd.notna(dry_val) and pd.notna(rain_val) else np.nan
            pct_val = (diff_val / dry_val * 100.0) if pd.notna(diff_val) and dry_val > 0 else np.nan
            summary_rows.append(
                {
                    "Vehicle Class": VEHICLE_LABELS[col],
                    "No Rain Mean": round(dry_val, 3) if pd.notna(dry_val) else None,
                    "Rain Only Mean": round(rain_val, 3) if pd.notna(rain_val) else None,
                    "Diff (veh/img)": round(diff_val, 3) if pd.notna(diff_val) else None,
                    "Change (%)": f"{pct_val:+.1f}%" if pd.notna(pct_val) else "N/A",
                }
            )
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)


def render_tab3_timeline(
    events_df: pd.DataFrame,
    rain_mode: str,
    selected_lines: list[str],
    max_bts_dist: float,
    min_bus_routes: int,
) -> None:
    """Render Tab 3: hourly stacked composition, animated shift, and 24h polar clock."""
    st.subheader("Hourly Traffic Timeline (06:00–21:00)")
    st.caption(
        f"Responding to Rain Mode ({rain_mode}), active BTS filters, and Min Bus Routes >= {min_bus_routes}."
    )

    tab3_df = _filter_events(
        events_df,
        rain_mode=rain_mode,
        hour_range=(6, 21),
        selected_lines=selected_lines,
        max_bts_dist=max_bts_dist,
        min_bus_routes=min_bus_routes,
    )
    if tab3_df.empty:
        st.warning("No observations match the active Rain, BTS, and Bus Route filters.")
        return

    hourly = (
        tab3_df.groupby("hour", as_index=False)
        .agg(
            image_count=("total", "size"),
            mean_total=("total", "mean"),
            **{col: (col, "mean") for col in VEHICLE_CLASSES},
        )
        .sort_values("hour")
    )
    hourly["hour_label"] = hourly["hour"].astype(int).map(lambda h: f"{h:02d}:00")

    long_hourly = hourly.melt(
        id_vars=["hour", "hour_label", "image_count", "mean_total"],
        value_vars=VEHICLE_CLASSES,
        var_name="raw_class",
        value_name="mean_count",
    )
    long_hourly["vehicle_class"] = long_hourly["raw_class"].map(VEHICLE_LABELS)

    hour_order = hourly["hour_label"].tolist()
    class_order = [VEHICLE_LABELS[v] for v in VEHICLE_CLASSES]

    stacked_fig = px.bar(
        long_hourly,
        x="hour_label",
        y="mean_count",
        color="vehicle_class",
        barmode="stack",
        category_orders={"hour_label": hour_order, "vehicle_class": class_order},
        color_discrete_map=VEHICLE_COLORS,
        hover_data={"mean_count": ":.3f", "mean_total": ":.2f", "image_count": ":,"},
        labels={
            "hour_label": "Hour of Day (local time)",
            "mean_count": "Mean Vehicle Count (vehicles / image)",
            "vehicle_class": "Vehicle Class",
            "mean_total": "Hourly Mean Total",
            "image_count": "Images (n)",
        },
        title="Stacked Hourly Vehicle Composition Across Filtered Bangkok CCTV Cameras",
        template="plotly_white",
    )
    stacked_fig.update_layout(height=400, legend_title_text="Vehicle Class")
    st.plotly_chart(stacked_fig, use_container_width=True)

    col_anim, col_polar = st.columns([1.25, 1.0])
    with col_anim:
        max_y = float(long_hourly["mean_count"].max()) * 1.15 if not long_hourly.empty else 1.0
        anim_fig = px.bar(
            long_hourly,
            x="vehicle_class",
            y="mean_count",
            color="vehicle_class",
            animation_frame="hour_label",
            category_orders={"hour_label": hour_order, "vehicle_class": class_order},
            color_discrete_map=VEHICLE_COLORS,
            range_y=[0.0, max_y],
            labels={
                "vehicle_class": "Vehicle Class",
                "mean_count": "Mean Vehicles / Image",
                "hour_label": "Hour",
            },
            title="Hour-by-Hour Class Shift (Play / Scrub 06:00–21:00)",
            template="plotly_white",
        )
        anim_fig.update_layout(height=420, showlegend=False)
        st.plotly_chart(anim_fig, use_container_width=True)

    with col_polar:
        clock_hours = pd.DataFrame({"hour": list(range(24))})
        clock_hours["hour_label"] = clock_hours["hour"].map(lambda h: f"{h:02d}:00")
        polar_df = clock_hours.merge(hourly[["hour", "mean_total", "image_count"]], on="hour", how="left")
        polar_df["mean_total"] = polar_df["mean_total"].fillna(0.0)
        polar_df["image_count"] = polar_df["image_count"].fillna(0).astype(int)

        polar_fig = px.bar_polar(
            polar_df,
            r="mean_total",
            theta="hour_label",
            color="mean_total",
            category_orders={"hour_label": clock_hours["hour_label"].tolist()},
            color_continuous_scale="Cividis",
            hover_data={"mean_total": ":.2f", "image_count": ":,"},
            labels={
                "mean_total": "Mean Vehicles / Image",
                "hour_label": "Hour",
                "image_count": "Images (n)",
            },
            title="24-Hour Clock Dial: Traffic Intensity",
        )
        polar_fig.update_polars(angularaxis_direction="clockwise", angularaxis_rotation=90)
        polar_fig.update_layout(
            height=420,
            coloraxis_colorbar_title="Veh/Img",
            polar_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(polar_fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Tab 4: Dynamic NetworkX + PyVis Corridor & Transit Proximity Network
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Building CCTV corridor network...")
def build_corridor_network(edge_dist_km: float, detect_communities: bool) -> dict[str, object]:
    """Build cached CCTV proximity graph, centralities, communities, and summary stats."""
    nodes_df = load_camera_nodes()
    graph = nx.Graph()
    records = nodes_df.to_dict(orient="records")

    for row in records:
        cam_id = int(row["camera_id"])
        graph.add_node(
            cam_id,
            location_en=str(row["location_en"]),
            bts_station_name=str(row["bts_station_name"]),
            bts_station_id=str(row["bts_station_id"]),
            bts_line=str(row["bts_line"]),
            mean_vehicles=float(row["mean_vehicles"]),
            latitude=float(row["latitude"]),
            longitude=float(row["longitude"]),
        )

    n_nodes = len(records)
    for i in range(n_nodes):
        u = records[i]
        u_id = int(u["camera_id"])
        u_station = str(u["bts_station_id"])
        u_bts_dist = float(u["nearest_bts_dist_m"])
        for j in range(i + 1, n_nodes):
            v = records[j]
            v_id = int(v["camera_id"])
            dist_km = _haversine_km(
                float(u["latitude"]),
                float(u["longitude"]),
                float(v["latitude"]),
                float(v["longitude"]),
            )
            near_corridor = dist_km <= float(edge_dist_km)
            v_station = str(v["bts_station_id"])
            v_bts_dist = float(v["nearest_bts_dist_m"])
            shared_bts_hub = (
                u_station not in ("", "Unknown", "N/A")
                and u_station == v_station
                and u_bts_dist <= MAX_BTS_HUB_DIST_M
                and v_bts_dist <= MAX_BTS_HUB_DIST_M
            )
            if near_corridor or shared_bts_hub:
                weight = 1.0 / max(dist_km, MIN_DIST_FOR_WEIGHT_KM)
                graph.add_edge(u_id, v_id, weight=float(weight), distance_km=float(round(dist_km, 3)))

    degree_map = dict(graph.degree())
    betweenness = nx.betweenness_centrality(graph)
    closeness = nx.closeness_centrality(graph)
    pagerank = (
        nx.pagerank(graph, weight="weight")
        if graph.number_of_edges() > 0
        else {n: 1.0 / max(n_nodes, 1) for n in graph.nodes()}
    )

    node_to_comm: dict[int, int] = {}
    community_stats_rows: list[dict[str, object]] = []
    if detect_communities and graph.number_of_nodes() > 0:
        raw_comms = nx.community.greedy_modularity_communities(graph, weight="weight")
        sorted_comms = sorted(raw_comms, key=lambda c: (-len(c), min(c)))
        for comm_id, members in enumerate(sorted_comms):
            member_ids = [int(m) for m in members]
            for m in member_ids:
                node_to_comm[m] = comm_id
            mean_v = float(np.mean([graph.nodes[m]["mean_vehicles"] for m in member_ids]))
            community_stats_rows.append(
                {"Community": comm_id, "Cameras": len(member_ids), "Mean Vehicles": round(mean_v, 2)}
            )

    rows = []
    for node_id, attrs in graph.nodes(data=True):
        cid = int(node_id)
        rows.append(
            {
                "camera_id": cid,
                "location_en": attrs["location_en"],
                "bts_station_name": attrs["bts_station_name"],
                "bts_line": attrs["bts_line"],
                "mean_vehicles": round(float(attrs["mean_vehicles"]), 2),
                "Community": int(node_to_comm.get(cid, 0)) if detect_communities else None,
                "Degree": int(degree_map[cid]),
                "Betweenness": float(betweenness[cid]),
                "Closeness": float(closeness[cid]),
                "PageRank": float(pagerank[cid]),
            }
        )

    metrics_df = pd.DataFrame(rows).sort_values(
        ["Betweenness", "Degree", "camera_id"], ascending=[False, False, True]
    ).reset_index(drop=True)

    is_connected = nx.is_connected(graph) if graph.number_of_nodes() > 0 else False
    components_list = list(nx.connected_components(graph))
    lcc_nodes_set = max(components_list, key=len) if components_list else set()
    lcc_sub = graph.subgraph(lcc_nodes_set)
    if lcc_sub.number_of_nodes() > 1:
        diameter = int(nx.diameter(lcc_sub))
        avg_path_length = float(nx.average_shortest_path_length(lcc_sub))
    else:
        diameter = 0
        avg_path_length = 0.0

    summary = {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "density": float(nx.density(graph)),
        "diameter": diameter,
        "avg_clustering": float(nx.average_clustering(graph)) if graph.number_of_nodes() > 0 else 0.0,
        "avg_path_length": avg_path_length,
        "is_connected": is_connected,
        "n_components": len(components_list),
        "lcc_nodes": len(lcc_nodes_set),
    }

    return {
        "graph": graph,
        "metrics_df": metrics_df,
        "community_stats": pd.DataFrame(community_stats_rows),
        "summary": summary,
    }


def _normalize_positions(pos: dict[int, tuple[float, float]]) -> dict[int, tuple[float, float]]:
    """Center and scale layout coordinates into [-1, 1] preserving aspect ratio."""
    if not pos:
        return {}
    coords = np.array(list(pos.values()), dtype=float)
    center = coords.mean(axis=0)
    shifted = coords - center
    max_span = float(np.max(np.abs(shifted))) if len(shifted) else 1.0
    scale = max_span if max_span > 1e-9 else 1.0
    normed = shifted / scale
    return {
        node_id: (float(normed[idx, 0]), float(normed[idx, 1]))
        for idx, node_id in enumerate(pos.keys())
    }


@st.cache_data(show_spinner="Computing network layout...")
def compute_network_layout(
    edge_dist_km: float,
    layout_algo: str,
    spring_k: float,
) -> dict[int, tuple[float, float]]:
    """Compute normalized [-1, 1] 2D node positions for the selected layout algorithm."""
    net_data = build_corridor_network(edge_dist_km, detect_communities=False)
    graph: nx.Graph = net_data["graph"]
    n_nodes = graph.number_of_nodes()
    if n_nodes == 0:
        return {}

    if layout_algo == "forceatlas2":
        if hasattr(nx, "forceatlas2_layout"):
            try:
                raw_pos = nx.forceatlas2_layout(graph, seed=42)
            except Exception:
                raw_pos = nx.spring_layout(graph, k=1.4 / math.sqrt(n_nodes), seed=42, iterations=100)
        else:
            raw_pos = nx.spring_layout(graph, k=1.4 / math.sqrt(n_nodes), seed=42, iterations=100)
    elif layout_algo == "spring":
        raw_pos = nx.spring_layout(graph, k=spring_k, seed=42, iterations=100)
    elif layout_algo == "kamada_kawai":
        try:
            raw_pos = nx.kamada_kawai_layout(graph)
        except Exception:
            raw_pos = nx.spring_layout(graph, seed=42)
    elif layout_algo == "shell_by_degree":
        deg_sorted = [n for n, _ in sorted(graph.degree(), key=lambda item: item[1], reverse=True)]
        cut1 = max(1, len(deg_sorted) // 4)
        cut2 = max(cut1 + 1, (len(deg_sorted) * 2) // 3)
        shells = [s for s in (deg_sorted[:cut1], deg_sorted[cut1:cut2], deg_sorted[cut2:]) if s]
        raw_pos = nx.shell_layout(graph, nlist=shells)
    elif layout_algo == "circular":
        raw_pos = nx.circular_layout(graph)
    else:
        # geographic (lat/lon): [longitude, -latitude] so North maps upward in PyVis canvas
        raw_pos = {
            int(n): (float(attrs["longitude"]), -float(attrs["latitude"]))
            for n, attrs in graph.nodes(data=True)
        }

    return _normalize_positions({int(k): (float(v[0]), float(v[1])) for k, v in raw_pos.items()})


def _resolve_node_overlaps(
    coords: np.ndarray,
    radii: np.ndarray,
    padding: float = 4.0,
    iterations: int = 25,
) -> np.ndarray:
    """Push overlapping nodes apart iteratively using scipy.spatial.cKDTree."""
    pts = coords.copy()
    n = len(pts)
    if n < 2:
        return pts
    max_search_dist = float(np.max(radii) * 2.5 + padding)
    for _ in range(iterations):
        tree = cKDTree(pts)
        pairs = tree.query_pairs(r=max_search_dist)
        if not pairs:
            break
        moved = False
        for i, j in pairs:
            delta = pts[j] - pts[i]
            dist = float(np.linalg.norm(delta))
            min_dist = float(radii[i] + radii[j] + padding)
            if dist < min_dist:
                if dist < 1e-6:
                    angle = ((i * 37 + j * 17) % 360) * (math.pi / 180.0)
                    direction = np.array([math.cos(angle), math.sin(angle)])
                else:
                    direction = delta / dist
                shift = 0.5 * (min_dist - dist) * direction
                pts[i] -= shift
                pts[j] += shift
                moved = True
        if not moved:
            break
    return pts


@st.cache_data(show_spinner="Running random graph comparison...")
def compute_random_baseline(n_nodes: int, n_edges: int, n_trials: int = 5) -> dict[str, float]:
    """Simulate Erdős-Rényi G(n, m) graphs to obtain baseline clustering & path length."""
    if n_nodes < 2 or n_edges <= 0:
        return {"clustering": 0.0, "path_length": 0.0}
    clust_vals = []
    path_vals = []
    for seed in range(n_trials):
        rg = nx.gnm_random_graph(n_nodes, n_edges, seed=seed)
        clust_vals.append(float(nx.average_clustering(rg)))
        lcc = rg.subgraph(max(nx.connected_components(rg), key=len))
        if lcc.number_of_nodes() > 1:
            path_vals.append(float(nx.average_shortest_path_length(lcc)))
    return {
        "clustering": float(np.mean(clust_vals)) if clust_vals else 0.0,
        "path_length": float(np.mean(path_vals)) if path_vals else 0.0,
    }


def _inject_pyvis_overlays(html_str: str, legend_html: str) -> str:
    """Inject optional Viridis color legend and white-background Download JPG button."""
    download_btn_html = """
<div id="network-download-wrap" style="position:fixed;top:12px;right:14px;z-index:9999;">
  <button id="download-jpg-btn" onclick="downloadNetworkJpg()" style="
    background:#111827;color:#ffffff;border:1px solid #374151;border-radius:6px;
    padding:7px 12px;font-family:system-ui,-apple-system,sans-serif;font-size:12px;
    font-weight:600;cursor:pointer;box-shadow:0 2px 6px rgba(0,0,0,0.18);">
    Download JPG
  </button>
</div>
<script>
function downloadNetworkJpg() {
  var srcCanvas = document.querySelector('#mynetwork canvas');
  if (!srcCanvas) { alert('Network canvas is not ready yet.'); return; }
  var outCanvas = document.createElement('canvas');
  outCanvas.width = srcCanvas.width;
  outCanvas.height = srcCanvas.height;
  var ctx = outCanvas.getContext('2d');
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, outCanvas.width, outCanvas.height);
  ctx.drawImage(srcCanvas, 0, 0);
  var link = document.createElement('a');
  link.download = 'bangkok_cctv_network.jpg';
  link.href = outCanvas.toDataURL('image/jpeg', 0.95);
  link.click();
}
</script>
"""
    injection = f"{legend_html}\n{download_btn_html}\n</body>"
    if "</body>" in html_str:
        return html_str.replace("</body>", injection, 1)
    return html_str + legend_html + download_btn_html


def _build_interactive_pyvis_html(
    graph: nx.Graph,
    metrics_df: pd.DataFrame,
    pos_map: dict[int, tuple[float, float]],
    *,
    detect_communities: bool,
    size_by: str,
    single_size: int,
    size_range: tuple[int, int],
    color_by: str,
    scale_factor: int,
    prevent_overlap: bool,
    label_font_size: int,
    n_labels: int,
    label_value_metric: str,
    show_edges: bool,
    edge_width_by_weight: bool,
    hide_weakest_pct: int,
) -> tuple[str, int]:
    """Generate customized PyVis HTML with layout, ranking colors, noverlap, and overlays."""
    metric_col_map = {
        "degree": "Degree",
        "betweenness": "Betweenness",
        "closeness": "Closeness",
        "pagerank": "PageRank",
    }

    df = metrics_df.copy()
    node_ids = df["camera_id"].tolist()

    # Node sizing
    if size_by == "single size":
        sizes = np.full(len(df), float(single_size))
        rank_basis = df["Degree"].to_numpy(dtype=float)
    else:
        col = metric_col_map[size_by]
        vals = df[col].to_numpy(dtype=float)
        rank_basis = vals
        v_min, v_max = float(vals.min()), float(vals.max())
        if v_max > v_min:
            norm = (vals - v_min) / (v_max - v_min)
        else:
            norm = np.full(len(vals), 0.5)
        sizes = size_range[0] + norm * (size_range[1] - size_range[0])

    # Top N labeled nodes
    top_label_indices = set(np.argsort(-rank_basis)[:n_labels].tolist()) if n_labels > 0 else set()

    # Node coloring + optional Viridis legend
    legend_html = ""
    if color_by == "community" and detect_communities:
        node_colors = [
            CLUSTER_HEX_PALETTE[int(c) % len(CLUSTER_HEX_PALETTE)]
            for c in df["Community"]
        ]
    elif color_by == "single color":
        node_colors = ["#0072B2"] * len(df)
    else:
        col = metric_col_map[color_by]
        vals = df[col].to_numpy(dtype=float)
        ranks = rankdata(vals, method="average")
        norm_ranks = (ranks - 1.0) / max(len(ranks) - 1.0, 1.0) if len(ranks) > 1 else np.array([0.5])
        viridis = matplotlib.colormaps["viridis"]
        node_colors = [mcolors.to_hex(viridis(float(r))) for r in norm_ranks]

        v_low, v_high = float(vals.min()), float(vals.max())
        stops = ", ".join(mcolors.to_hex(viridis(t)) for t in np.linspace(0, 1, 6))
        legend_html = f"""
<div id="viridis-legend" style="position:fixed;top:12px;left:14px;z-index:9999;
  background:rgba(255,255,255,0.94);border:1px solid #d1d5db;border-radius:6px;
  padding:8px 10px;font-family:system-ui,-apple-system,sans-serif;font-size:11.5px;color:#111827;
  box-shadow:0 2px 6px rgba(0,0,0,0.12);min-width:170px;">
  <div style="font-weight:600;margin-bottom:4px;">Colored by {col} (rank)</div>
  <div style="height:10px;border-radius:3px;background:linear-gradient(to right,{stops});"></div>
  <div style="display:flex;justify-content:space-between;margin-top:3px;font-size:10.5px;color:#374151;">
    <span>Low ({v_low:.3f})</span><span>High ({v_high:.3f})</span>
  </div>
</div>
"""

    # Scale positions and optionally apply cKDTree overlap prevention
    half_scale = scale_factor / 2.0
    raw_xy = np.array(
        [[pos_map[cid][0] * half_scale, pos_map[cid][1] * half_scale] for cid in node_ids],
        dtype=float,
    )
    if prevent_overlap:
        raw_xy = _resolve_node_overlaps(raw_xy, sizes, padding=4.0, iterations=25)

    net = Network(
        height="720px",
        width="100%",
        bgcolor="#ffffff",
        font_color="black",
        notebook=False,
        cdn_resources="in_line",
    )

    for idx, row in enumerate(df.itertuples(index=False)):
        cid = int(row.camera_id)
        x_val = float(raw_xy[idx, 0])
        y_val = float(raw_xy[idx, 1])

        if idx in top_label_indices:
            node_label = f"{cid}"
            if label_value_metric != "none":
                val_col = metric_col_map[label_value_metric]
                metric_val = getattr(row, val_col)
                val_txt = f"{int(metric_val)}" if val_col == "Degree" else f"{metric_val:.3f}"
                node_label = f"{cid} ({val_txt})"
        else:
            node_label = ""

        comm_txt = f"{int(row.Community)}" if detect_communities and row.Community is not None else "N/A"
        hover_title = (
            f"Camera {cid} — {row.location_en}\n"
            f"Nearest BTS: {row.bts_station_name}\n"
            f"Mean Vehicles: {row.mean_vehicles:.2f} veh/img | Community: {comm_txt}\n"
            f"Degree: {row.Degree}\n"
            f"Betweenness: {row.Betweenness:.4f}\n"
            f"Closeness: {row.Closeness:.4f}\n"
            f"PageRank: {row.PageRank:.4f}"
        )

        net.add_node(
            cid,
            label=node_label,
            title=hover_title,
            x=x_val,
            y=y_val,
            size=float(sizes[idx]),
            physics=False,
            color={
                "background": node_colors[idx],
                "border": "#222222",
                "highlight": {"background": node_colors[idx], "border": "#000000"},
            },
            font={"size": int(label_font_size), "color": "#111111"},
            borderWidth=1.3,
        )

    edges_shown = 0
    if show_edges and graph.number_of_edges() > 0:
        all_weights = [float(attrs.get("weight", 1.0)) for _, _, attrs in graph.edges(data=True)]
        threshold = float(np.percentile(all_weights, hide_weakest_pct)) if hide_weakest_pct > 0 else -1.0
        for u, v, attrs in graph.edges(data=True):
            w = float(attrs.get("weight", 1.0))
            if w < threshold:
                continue
            width = float(np.clip(0.8 + 0.55 * w, 0.8, 6.0)) if edge_width_by_weight else 1.2
            dist_km = float(attrs.get("distance_km", 0.0))
            net.add_edge(
                int(u),
                int(v),
                width=width,
                color="rgba(120, 120, 120, 0.42)",
                title=f"Distance: {dist_km:.2f} km | Weight: {w:.2f}",
            )
            edges_shown += 1

    net.set_options(
        '{"physics":{"enabled":false},"interaction":{"hover":true,"navigationButtons":true}}'
    )
    raw_html = net.generate_html()
    return _inject_pyvis_overlays(raw_html, legend_html), edges_shown


def _render_degree_plot_oo(graph: nx.Graph, scale_mode: str) -> plt.Figure:
    """Build Matplotlib OO degree distribution figure (Histogram or Log-log CCDF)."""
    degrees = np.array([d for _, d in graph.degree()], dtype=int)
    fig, ax = plt.subplots(figsize=(6.5, 4.7), constrained_layout=True)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if scale_mode == "Histogram":
        vals, counts = np.unique(degrees, return_counts=True)
        probs = counts / float(max(len(degrees), 1))
        ax.bar(vals, probs, width=0.72, color="#0072B2", edgecolor="#222222", linewidth=0.6)
        mean_k = float(np.mean(degrees)) if len(degrees) else 0.0
        ax.axvline(mean_k, color="#D55E00", linestyle="--", linewidth=1.5, label=f"Mean k = {mean_k:.2f}")
        ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)
        ax.set_axisbelow(True)
        ax.set_xlabel("Node Degree k (connected cameras)", fontsize=10)
        ax.set_ylabel("Probability P(k)", fontsize=10)
        ax.set_title("Degree Distribution P(k)", fontsize=11.5, fontweight="bold")
        ax.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=9)
    else:
        pos_deg = degrees[degrees > 0]
        if len(pos_deg) == 0:
            ax.text(0.5, 0.5, "No edges present (all degrees = 0)", ha="center", va="center", transform=ax.transAxes)
        else:
            unique_k = np.sort(np.unique(pos_deg))
            ccdf = np.array([np.mean(pos_deg >= k) for k in unique_k], dtype=float)
            ax.scatter(unique_k, ccdf, s=42, color="#0072B2", edgecolor="#111111", zorder=3, label="Observed CCDF P(K >= k)")
            if unique_k.max() > unique_k.min():
                k_line = np.linspace(float(unique_k.min()), float(unique_k.max()), 50)
                c0 = float(ccdf[0])
                k0 = float(unique_k[0])
                # CCDF for PDF ~ k^-alpha scales as k^-(alpha - 1)
                ax.plot(k_line, c0 * (k_line / k0) ** (-1.0), "--", color="#009E73", linewidth=1.4, label="Power-law alpha = 2 (k^-1)")
                ax.plot(k_line, c0 * (k_line / k0) ** (-2.0), ":", color="#D55E00", linewidth=1.6, label="Power-law alpha = 3 (k^-2)")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.35)
            ax.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.5)
        ax.set_xlabel("Node Degree k (log scale)", fontsize=10)
        ax.set_ylabel("CCDF P(K >= k) (log scale)", fontsize=10)
        ax.set_title("Complementary Cumulative Degree Distribution (Log-Log)", fontsize=11.0, fontweight="bold")

    return fig


def render_tab4_network() -> None:
    """Render Tab 4 with Network Visualization and Network Analysis sub-tabs."""
    st.subheader("CCTV Corridor & Transit Proximity Network (NetworkX + PyVis)")

    net_viz_tab, net_analysis_tab = st.tabs(["Network Visualization", "Network Analysis"])

    # Defaults preserved in session_state or read cleanly from controls inside Network Visualization
    with net_viz_tab:
        ctrl_col, viz_col = st.columns([1.0, 2.8])

        with ctrl_col:
            edge_dist_km = st.slider(
                "Corridor Distance Threshold (km)",
                min_value=0.6,
                max_value=2.5,
                value=1.2,
                step=0.1,
            )
            detect_communities = st.checkbox("Detect Communities", value=True)
            net_data = build_corridor_network(edge_dist_km, detect_communities)
            graph: nx.Graph = net_data["graph"]
            metrics_df: pd.DataFrame = net_data["metrics_df"]
            comm_stats_df: pd.DataFrame = net_data["community_stats"]
            summary: dict[str, object] = net_data["summary"]

            if detect_communities and not comm_stats_df.empty:
                with st.expander("Community Statistics", expanded=False):
                    st.caption(
                        f"Communities: {len(comm_stats_df)} | "
                        f"Avg size: {comm_stats_df['Cameras'].mean():.1f} cameras"
                    )
                    st.dataframe(comm_stats_df, use_container_width=True, hide_index=True)

            layout_algo = st.selectbox(
                "Layout Algorithm",
                options=[
                    "forceatlas2",
                    "spring",
                    "kamada_kawai",
                    "shell_by_degree",
                    "circular",
                    "geographic (lat/lon)",
                ],
                index=0,
            )
            spring_k = 1.0
            if layout_algo == "spring":
                spring_k = st.slider("Node Spacing (spring k)", min_value=0.2, max_value=3.0, value=1.0, step=0.1)

            size_by = st.selectbox(
                "Node Size By",
                options=["single size", "degree", "betweenness", "closeness", "pagerank"],
                index=2,
            )
            if size_by == "single size":
                single_size = st.slider("Node Size", min_value=10, max_value=45, value=20, step=1)
                size_range = (10, 30)
            else:
                single_size = 20
                size_range = st.slider("Node Size Range", min_value=5, max_value=60, value=(10, 30), step=1)

            color_options = (["community"] if detect_communities else []) + [
                "single color",
                "degree",
                "betweenness",
                "closeness",
                "pagerank",
            ]
            color_by = st.selectbox("Node Color By", options=color_options, index=0)

            scale_factor = st.slider("Graph Size", min_value=500, max_value=3000, value=1400, step=100)
            prevent_overlap = st.checkbox("Prevent Node Overlap (Noverlap)", value=True)
            label_font_size = st.slider("Label Font Size", min_value=8, max_value=28, value=14, step=1)
            n_labels = st.slider("Show Labels for N Largest Nodes", min_value=0, max_value=100, value=20, step=5)
            label_value_metric = st.selectbox(
                "Value in Label",
                options=["none", "degree", "betweenness", "closeness", "pagerank"],
                index=0,
            )

            show_edges = st.checkbox("Show Edges", value=True)
            edge_width_by_weight = st.checkbox("Edge Width by Weight", value=True)
            hide_weakest_pct = st.slider("Hide Weakest Edges (%)", min_value=0, max_value=95, value=0, step=5)

        pos_map = compute_network_layout(edge_dist_km, layout_algo, spring_k)
        html_content, edges_shown = _build_interactive_pyvis_html(
            graph=graph,
            metrics_df=metrics_df,
            pos_map=pos_map,
            detect_communities=detect_communities,
            size_by=size_by,
            single_size=single_size,
            size_range=size_range,
            color_by=color_by,
            scale_factor=scale_factor,
            prevent_overlap=prevent_overlap,
            label_font_size=label_font_size,
            n_labels=n_labels,
            label_value_metric=label_value_metric,
            show_edges=show_edges,
            edge_width_by_weight=edge_width_by_weight,
            hide_weakest_pct=hide_weakest_pct,
        )

        with viz_col:
            st.caption(
                f"**Nodes:** {summary['nodes']}  |  "
                f"**Edges:** {edges_shown} / {summary['edges']}  |  "
                f"**Density:** {summary['density']:.4f}"
            )
            components.html(html_content, height=760, scrolling=False)
            st.download_button(
                "Download interactive graph (HTML)",
                data=html_content,
                file_name="bangkok_cctv_network.html",
                mime="text/html",
            )

    with net_analysis_tab:
        st.markdown("### Basic Statistics")
        s1, s2, s3, s4, s5, s6 = st.columns(6)
        s1.metric("Nodes", f"{summary['nodes']}")
        s2.metric("Edges", f"{summary['edges']}")
        s3.metric("Density", f"{summary['density']:.4f}")
        s4.metric("Diameter", f"{summary['diameter']}")
        s5.metric("Avg Clustering", f"{summary['avg_clustering']:.3f}")
        s6.metric("Avg Path Length", f"{summary['avg_path_length']:.2f}")

        if not summary["is_connected"]:
            st.caption(
                f"Network is disconnected ({summary['n_components']} components; "
                f"largest component has {summary['lcc_nodes']}/{summary['nodes']} nodes). "
                "Diameter and Avg Path Length are computed on the largest connected component."
            )

        if st.checkbox("Compare with a random graph (same number of nodes and edges)", value=False):
            rand_stats = compute_random_baseline(int(summary["nodes"]), int(summary["edges"]))
            obs_c = float(summary["avg_clustering"])
            obs_l = float(summary["avg_path_length"])
            rand_c = rand_stats["clustering"]
            rand_l = rand_stats["path_length"]
            comp_rows = [
                {
                    "Metric": "Avg clustering C",
                    "This network": round(obs_c, 4),
                    "Random graph": round(rand_c, 4),
                    "Ratio": f"{obs_c / rand_c:.2f}x" if rand_c > 0 else "N/A",
                },
                {
                    "Metric": "Avg path length L",
                    "This network": round(obs_l, 4),
                    "Random graph": round(rand_l, 4),
                    "Ratio": f"{obs_l / rand_l:.2f}x" if rand_l > 0 else "N/A",
                },
            ]
            st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

        st.divider()
        left_col, right_col = st.columns(2)
        with left_col:
            st.markdown("### Degree Distribution")
            scale_mode = st.radio("Scale", ["Histogram", "Log-log (CCDF)"], horizontal=True)
            deg_fig = _render_degree_plot_oo(graph, scale_mode)
            st.pyplot(deg_fig)
            plt.close(deg_fig)

        with right_col:
            st.markdown("### Centrality Analysis")
            display_cols = ["camera_id", "location_en"]
            if detect_communities:
                display_cols.append("Community")
            display_cols.extend(["mean_vehicles", "Degree", "Betweenness", "Closeness", "PageRank"])
            st.dataframe(
                metrics_df[display_cols],
                height=400,
                hide_index=True,
                use_container_width=True,
            )


def main() -> None:
    """Configure Streamlit layout, sidebar controls, and 4 interactive tabs."""
    st.set_page_config(
        page_title="Bangkok CCTV Traffic & Transit Explorer",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.title("Bangkok CCTV Traffic, Weather & Transit Explorer")
    st.caption(
        "Exploratory integration of YOLO vehicle detections (60,740 images, 100 cameras), "
        "Open-Meteo weather, BTS stations, bus route density, and proximity network topology."
    )

    bts_df = load_bts_stations()
    events_df = load_traffic_events()

    baseline_mean_vehicles = float(events_df["total"].mean())
    available_lines = sorted(events_df["bts_line"].unique().tolist())
    max_bts_dist_val = int(np.ceil(float(events_df["nearest_bts_dist_m"].max()) / 50.0) * 50)
    max_bus_routes_val = int(events_df["unique_bus_routes_300m"].max())

    st.sidebar.header("Global Data Filters")
    rain_mode = st.sidebar.radio(
        "Rain Mode",
        options=["All (Rain + Dry)", "Rain Only", "No Rain"],
        index=0,
    )
    hour_range = st.sidebar.slider(
        "Hour of Day (6–21)",
        min_value=6,
        max_value=21,
        value=(6, 21),
        step=1,
    )
    overlay_bts = st.sidebar.checkbox("Overlay BTS Stations on Map", value=True)
    selected_lines = st.sidebar.multiselect(
        "BTS Line",
        options=available_lines,
        default=available_lines,
        format_func=lambda x: BTS_LINE_DISPLAY.get(x, x),
    )
    max_bts_dist = st.sidebar.slider(
        "Max Distance to BTS (m)",
        min_value=0,
        max_value=max_bts_dist_val,
        value=max_bts_dist_val,
        step=50,
    )
    min_bus_routes = st.sidebar.slider(
        "Min Bus Routes within 300m",
        min_value=0,
        max_value=max_bus_routes_val,
        value=0,
        step=1,
    )

    map_style_choice = st.sidebar.selectbox(
        "Select Base Map Style",
        options=list(BASE_MAP_STYLES.keys()),
        index=0,
    )
    base_map_style = BASE_MAP_STYLES[map_style_choice]

    with st.sidebar.expander("DBSCAN & KDE Parameters", expanded=False):
        eps_km = st.slider("eps (km)", min_value=0.5, max_value=2.5, value=1.2, step=0.1)
        min_samples = st.slider("min_samples", min_value=2, max_value=10, value=4, step=1)
        num_top_clusters = st.slider("Top Clusters to Show", min_value=1, max_value=12, value=7, step=1)
        kde_bandwidth = st.slider(
            "KDE bandwidth (degree)",
            min_value=0.004,
            max_value=0.030,
            value=0.010,
            step=0.002,
            format="%.3f",
        )

    filtered_events = _filter_events(
        events_df,
        rain_mode=rain_mode,
        hour_range=hour_range,
        selected_lines=selected_lines,
        max_bts_dist=float(max_bts_dist),
        min_bus_routes=min_bus_routes,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Spatial & Hotspot Analysis",
            "2. Rain × Transit Overlap",
            "3. Hourly Traffic Timeline",
            "4. CCTV Corridor Network",
        ]
    )

    with tab1:
        render_tab1_spatial(
            filtered_df=filtered_events,
            baseline_mean_vehicles=baseline_mean_vehicles,
            bts_df=bts_df,
            selected_lines=selected_lines,
            overlay_bts=overlay_bts,
            base_map_style=base_map_style,
            eps_km=float(eps_km),
            min_samples=int(min_samples),
            num_top_clusters=int(num_top_clusters),
            kde_bandwidth=float(kde_bandwidth),
        )

    with tab2:
        render_tab2_rain_transit(
            events_df=events_df,
            hour_range=hour_range,
            selected_lines=selected_lines,
            min_bus_routes=min_bus_routes,
        )

    with tab3:
        render_tab3_timeline(
            events_df=events_df,
            rain_mode=rain_mode,
            selected_lines=selected_lines,
            max_bts_dist=float(max_bts_dist),
            min_bus_routes=min_bus_routes,
        )

    with tab4:
        render_tab4_network()


if __name__ == "__main__":
    main()
