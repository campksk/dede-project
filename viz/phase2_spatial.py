"""Generate Phase 2 spatial maps and clustering charts from camera traffic summaries."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import pydeck as pdk
from sklearn.cluster import DBSCAN
from sklearn.neighbors import KernelDensity


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CAMERA_CSV = ROOT / "insight" / "results" / "traffic_by_camera.csv"
DEFAULT_SPATIAL_CSV = ROOT / "scraped_data" / "cctv_spatial_features.csv"
DEFAULT_OUTPUT_DIR = ROOT / "viz" / "outputs"

CARTODB_POSITRON_STYLE = "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json"

TOOLTIP_STYLE = {
    "backgroundColor": "rgba(255, 255, 255, 0.96)",
    "color": "#111111",
    "fontFamily": "system-ui, -apple-system, sans-serif",
    "fontSize": "12px",
    "padding": "8px 10px",
    "borderRadius": "6px",
    "border": "1px solid #cccccc",
}

# Okabe-Ito color-blind-safe RGBA colors by BTS line
BTS_LINE_COLORS = {
    "เส้นทางรถไฟฟ้าบีทีเอส สายสุขุมวิท (สีเขียวอ่อน)": [0, 158, 115, 220],
    "เส้นทางรถไฟฟ้าบีทีเอส สายสีลม (สีเขียวเข้ม)": [0, 114, 178, 220],
    "เส้นทางรถไฟฟ้า สายสีทอง": [230, 159, 0, 220],
}
DEFAULT_LINE_COLOR = [127, 127, 127, 220]

# 12 distinct color-blind-friendly RGB colors (Paul Tol qualitative palette)
CLUSTER_RGB_PALETTE = [
    [0, 119, 187],    # Cobalt blue
    [238, 119, 51],   # Bright orange
    [17, 119, 51],    # Forest green
    [204, 51, 17],    # Crimson red
    [170, 68, 153],   # Purple
    [68, 170, 153],   # Teal
    [221, 204, 119],  # Sand gold
    [136, 204, 238],  # Sky cyan
    [51, 34, 136],    # Indigo
    [204, 102, 119],  # Rose
    [136, 34, 85],    # Wine
    [153, 153, 51],   # Olive
]
NOISE_RGBA = [150, 150, 150, 110]
NOISE_HEX = "#969696"
DBSCAN_EPS_KM = 1.2
DBSCAN_MIN_SAMPLES = 4
EARTH_RADIUS_KM = 6371.0

# Blue-to-red color-blind-aware gradient stops for KDE density [0.0 -> 1.0]
KDE_GRADIENT_STOPS = [
    (0.00, np.array([44, 123, 182], dtype=float)),   # Deep blue (low)
    (0.25, np.array([171, 217, 233], dtype=float)),  # Sky blue
    (0.50, np.array([254, 224, 144], dtype=float)),  # Pale amber
    (0.75, np.array([244, 109, 67], dtype=float)),   # Orange-red
    (1.00, np.array([215, 25, 28], dtype=float)),    # Deep red (high)
]


def load_camera_spatial_data(camera_csv: Path, spatial_csv: Path) -> pd.DataFrame:
    """Merge per-camera traffic metrics with selected spatial columns on camera_id."""
    camera_df = pd.read_csv(camera_csv)
    spatial_cols = ["camera_id", "location_en", "location_detail_en", "latitude", "longitude"]
    spatial_df = pd.read_csv(spatial_csv, usecols=spatial_cols)

    merged = camera_df.merge(
        spatial_df,
        on="camera_id",
        how="inner",
        validate="one_to_one",
    )
    merged["latitude"] = pd.to_numeric(merged["latitude"], errors="coerce")
    merged["longitude"] = pd.to_numeric(merged["longitude"], errors="coerce")
    merged["mean_vehicles"] = pd.to_numeric(merged["mean_vehicles"], errors="coerce")
    merged = merged.dropna(subset=["latitude", "longitude", "mean_vehicles"]).copy()

    for col in ["location_en", "location_detail_en", "bts_station_name", "bts_line"]:
        merged[col] = merged[col].fillna("N/A").astype(str)

    # PyDeck requires [longitude, latitude] coordinate order
    merged["position"] = [
        [float(lon), float(lat)]
        for lon, lat in zip(merged["longitude"], merged["latitude"])
    ]
    return merged.sort_values("camera_id").reset_index(drop=True)


def _coords_lon_lat(df: pd.DataFrame) -> list[list[float]]:
    """Return coordinates in PyDeck's [longitude, latitude] order."""
    return [
        [float(lon), float(lat)]
        for lon, lat in zip(df["longitude"], df["latitude"])
    ]


def _save_deck(deck: pdk.Deck, output_path: Path) -> Path:
    """Save a PyDeck map to HTML with explicit UTF-8 encoding for Thai station names."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    html = deck.to_html(as_string=True)
    if html is None:
        deck.to_html(str(output_path), open_browser=False)
    else:
        output_path.write_text(html, encoding="utf-8")
    return output_path


def _style_static_axes(ax: Axes) -> None:
    """Apply clean publication styling to a Matplotlib Axes object."""
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#444444")
    ax.spines["bottom"].set_color("#444444")
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35, color="#888888")
    ax.set_axisbelow(True)


def _save_static_figure(fig: Figure, output_path: Path) -> None:
    """Render a Matplotlib Figure to BytesIO and write PNG bytes safely on Windows."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with io.BytesIO() as buffer:
        fig.savefig(buffer, format="png", dpi=220, bbox_inches="tight", facecolor="white")
        png_bytes = buffer.getvalue()
    plt.close(fig)
    try:
        output_path.unlink(missing_ok=True)
    except OSError:
        pass
    output_path.write_bytes(png_bytes)


def _interpolate_kde_rgb(value: float) -> list[int]:
    """Map a normalized [0, 1] density value onto a blue-to-red RGB gradient."""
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


def build_traffic_map(df: pd.DataFrame, output_dir: Path) -> Path:
    """Create PyDeck traffic intensity map combining HeatmapLayer and ScatterplotLayer."""
    map_df = df.copy()
    map_df["mean_vehicles_weight"] = map_df["mean_vehicles"].astype(float)
    map_df["radius_m"] = np.sqrt(map_df["mean_vehicles_weight"]) * 85.0
    map_df["fill_color"] = map_df["bts_line"].map(
        lambda line: BTS_LINE_COLORS.get(line, DEFAULT_LINE_COLOR)
    )
    # Round displayed value cleanly while preserving raw weights above
    map_df["mean_vehicles"] = map_df["mean_vehicles_weight"].round(2)

    records = map_df[
        [
            "camera_id",
            "location_en",
            "bts_station_name",
            "bts_line",
            "mean_vehicles",
            "mean_vehicles_weight",
            "radius_m",
            "fill_color",
            "position",
        ]
    ].to_dict(orient="records")

    heatmap_layer = pdk.Layer(
        "HeatmapLayer",
        data=records,
        id="traffic-heatmap",
        get_position="position",
        get_weight="mean_vehicles_weight",
        radius_pixels=48,
        intensity=1.2,
        threshold=0.05,
        opacity=0.55,
        color_range=[
            [255, 255, 178],
            [254, 204, 92],
            [253, 141, 60],
            [240, 59, 32],
            [189, 0, 38],
        ],
    )

    scatter_layer = pdk.Layer(
        "ScatterplotLayer",
        data=records,
        id="traffic-cameras",
        get_position="position",
        get_radius="radius_m",
        get_fill_color="fill_color",
        get_line_color=[25, 25, 25, 200],
        line_width_min_pixels=1,
        stroked=True,
        radius_min_pixels=4,
        radius_max_pixels=28,
        pickable=True,
        auto_highlight=True,
    )

    view_state = pdk.data_utils.compute_view(_coords_lon_lat(map_df))
    view_state.zoom = 11

    tooltip = {
        "html": (
            "<b>Camera {camera_id}</b><br/>"
            "<b>Location:</b> {location_en}<br/>"
            "<b>Nearest BTS:</b> {bts_station_name}<br/>"
            "<b>BTS Line:</b> {bts_line}<br/>"
            "<b>Mean Vehicles:</b> {mean_vehicles} / image"
        ),
        "style": TOOLTIP_STYLE,
    }

    deck = pdk.Deck(
        layers=[heatmap_layer, scatter_layer],
        initial_view_state=view_state,
        map_style=CARTODB_POSITRON_STYLE,
        tooltip=tooltip,
    )
    return _save_deck(deck, output_dir / "bangkok_traffic_map.html")


def run_dbscan_clustering(df: pd.DataFrame) -> pd.DataFrame:
    """Assign DBSCAN spatial clusters (1.2 km Haversine radius, min_samples=4) and cluster means."""
    clustered = df.sort_values("camera_id").reset_index(drop=True).copy()
    coords_rad = np.radians(clustered[["latitude", "longitude"]].to_numpy(dtype=float))
    model = DBSCAN(
        eps=DBSCAN_EPS_KM / EARTH_RADIUS_KM,
        min_samples=DBSCAN_MIN_SAMPLES,
        metric="haversine",
    )
    clustered["cluster"] = model.fit_predict(coords_rad).astype(int)
    clustered["cluster_mean_vehicles"] = (
        clustered.groupby("cluster")["mean_vehicles"].transform("mean").round(2)
    )
    print(f"DBSCAN cluster counts ({DBSCAN_EPS_KM:.1f} km Haversine, min_samples={DBSCAN_MIN_SAMPLES}):")
    print(clustered["cluster"].value_counts())
    return clustered


def _cluster_color_map(cluster_ids: list[int]) -> dict[int, list[int]]:
    """Map sorted non-noise cluster IDs to distinct RGB colors."""
    valid_ids = sorted(cid for cid in cluster_ids if cid != -1)
    return {
        cid: CLUSTER_RGB_PALETTE[idx % len(CLUSTER_RGB_PALETTE)]
        for idx, cid in enumerate(valid_ids)
    }


def build_dbscan_map(clustered_df: pd.DataFrame, output_dir: Path) -> Path:
    """Create PyDeck ScatterplotLayer map with noise context beneath clustered cameras."""
    map_df = clustered_df.copy()
    map_df["mean_vehicles"] = map_df["mean_vehicles"].round(2)
    map_df["cluster_label"] = map_df["cluster"].map(
        lambda cid: "Noise (-1)" if cid == -1 else f"Cluster {cid}"
    )

    clustered = map_df.loc[map_df["cluster"] != -1].copy()
    if clustered.empty:
        raise ValueError("DBSCAN produced no non-noise clusters to plot.")

    color_map = _cluster_color_map(clustered["cluster"].unique().tolist())
    clustered["fill_color"] = clustered["cluster"].map(lambda cid: [*color_map[cid], 225])

    tooltip_cols = [
        "cluster",
        "cluster_label",
        "camera_id",
        "location_en",
        "mean_vehicles",
        "cluster_mean_vehicles",
        "fill_color",
        "position",
    ]

    layers: list[pdk.Layer] = []
    noise_df = map_df.loc[map_df["cluster"] == -1].copy()
    if not noise_df.empty:
        noise_df["fill_color"] = [NOISE_RGBA for _ in range(len(noise_df))]
        noise_layer = pdk.Layer(
            "ScatterplotLayer",
            data=noise_df[tooltip_cols].to_dict(orient="records"),
            id="dbscan-noise",
            get_position="position",
            get_radius=130,
            get_fill_color="fill_color",
            get_line_color=[110, 110, 110, 140],
            line_width_min_pixels=0.8,
            stroked=True,
            radius_min_pixels=4,
            radius_max_pixels=12,
            pickable=True,
            auto_highlight=True,
        )
        layers.append(noise_layer)

    cluster_layer = pdk.Layer(
        "ScatterplotLayer",
        data=clustered[tooltip_cols].to_dict(orient="records"),
        id="dbscan-clusters",
        get_position="position",
        get_radius=240,
        get_fill_color="fill_color",
        get_line_color=[20, 20, 20, 210],
        line_width_min_pixels=1,
        stroked=True,
        radius_min_pixels=6,
        radius_max_pixels=22,
        pickable=True,
        auto_highlight=True,
    )
    layers.append(cluster_layer)

    view_state = pdk.data_utils.compute_view(_coords_lon_lat(map_df))
    tooltip = {
        "html": (
            "<b>{cluster_label}</b><br/>"
            "<b>Camera ID:</b> {camera_id}<br/>"
            "<b>Location:</b> {location_en}<br/>"
            "<b>Cluster Mean Vehicles:</b> {cluster_mean_vehicles} veh/img<br/>"
            "<b>Camera Mean Vehicles:</b> {mean_vehicles} veh/img"
        ),
        "style": TOOLTIP_STYLE,
    }

    deck = pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        map_style=CARTODB_POSITRON_STYLE,
        tooltip=tooltip,
    )
    return _save_deck(deck, output_dir / "bangkok_dbscan_map.html")


def plot_dbscan_cluster_sizes(clustered_df: pd.DataFrame, output_dir: Path) -> Path:
    """Create Matplotlib OO bar chart of camera counts and mean vehicles per DBSCAN cluster."""
    counts = clustered_df["cluster"].value_counts()
    cluster_means_map = (
        clustered_df.groupby("cluster")["cluster_mean_vehicles"].first().to_dict()
    )
    noise_count = int(counts.get(-1, 0))
    total_cameras = len(clustered_df)

    valid_counts = counts.drop(labels=[-1], errors="ignore").sort_values(ascending=False)
    cluster_ids = [int(cid) for cid in valid_counts.index]
    cluster_vals = [int(v) for v in valid_counts.values]
    cluster_means = [float(cluster_means_map[cid]) for cid in cluster_ids]

    color_map = _cluster_color_map(cluster_ids)
    bar_colors = [
        f"#{color_map[cid][0]:02x}{color_map[cid][1]:02x}{color_map[cid][2]:02x}"
        for cid in cluster_ids
    ]
    x_labels = [f"Cluster {cid}" for cid in cluster_ids]
    x_positions = np.arange(len(cluster_ids), dtype=float)

    if noise_count > 0:
        x_positions = np.append(x_positions, float(len(cluster_ids)) + 0.4)
        x_labels.append("Noise (-1)")
        cluster_vals.append(noise_count)
        cluster_means.append(float(cluster_means_map[-1]))
        bar_colors.append(NOISE_HEX)

    fig_width = max(11.5, 1.05 * len(x_positions) + 1.5)
    fig, ax = plt.subplots(figsize=(fig_width, 6.2), constrained_layout=True)
    fig.patch.set_facecolor("white")
    _style_static_axes(ax)

    bars = ax.bar(
        x_positions,
        cluster_vals,
        width=0.65,
        color=bar_colors,
        edgecolor="#222222",
        linewidth=0.7,
    )

    max_val = max(cluster_vals) if cluster_vals else 1
    # Extra vertical headroom keeps the comparison note box above the tallest bar label
    ax.set_ylim(0, max_val * 1.36)
    ax.set_xlim(x_positions[0] - 0.65, x_positions[-1] + 0.65)

    for bar, val, mean_veh in zip(bars, cluster_vals, cluster_means):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max_val * 0.02,
            f"n={val}\n{mean_veh:.1f} veh/img",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#222222",
        )

    if noise_count > 0 and len(cluster_ids) > 0:
        divider_x = (x_positions[-2] + x_positions[-1]) / 2
        ax.axvline(divider_x, color="#666666", linestyle=":", linewidth=1.1)

    clustered_total = total_cameras - noise_count
    noise_pct = (noise_count / total_cameras) * 100.0 if total_cameras > 0 else 0.0
    noise_note = (
        f"Noise (-1): {noise_count} cameras ({noise_pct:.1f}%, {cluster_means_map[-1]:.1f} veh/img)"
        if noise_count > 0
        else "Noise (-1): 0 cameras (0.0%)"
    )
    note_text = (
        f"Clustered: {clustered_total}/{total_cameras} cameras ({len(cluster_ids)} clusters)  |  "
        f"{noise_note}"
    )
    ax.text(
        0.99,
        0.97,
        note_text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.1,
        color="#222222",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#F8F9FA", "edgecolor": "#CCCCCC"},
    )

    rotation = 30 if len(x_positions) > 7 else 0
    ax.set_xticks(x_positions)
    ax.set_xticklabels(
        x_labels,
        fontsize=9.6,
        rotation=rotation,
        ha="right" if rotation else "center",
    )
    ax.set_xlabel("DBSCAN Spatial Cluster Assignment", fontsize=11, labelpad=8)
    ax.set_ylabel("Number of CCTV Cameras (cameras)", fontsize=11, labelpad=8)

    if cluster_ids:
        top_cid = cluster_ids[0]
        top_count = int(valid_counts.iloc[0])
        top_mean = float(cluster_means_map[top_cid])
        highest_cid = max(cluster_ids, key=lambda cid: cluster_means_map[cid])
        highest_mean = float(cluster_means_map[highest_cid])
        headline = (
            f"{DBSCAN_EPS_KM:.1f} km DBSCAN Finds {len(cluster_ids)} Spatial Clusters ({clustered_total}/{total_cameras} Cameras); "
            f"Cluster {highest_cid} Averages Highest Traffic ({highest_mean:.1f} veh/img)"
        )
        subtitle = (
            f"Largest cluster: Cluster {top_cid} (n={top_count}, {top_mean:.1f} veh/img); "
            f"bar labels show camera count and cluster mean vehicles/image "
            f"(eps={DBSCAN_EPS_KM:.1f} km Haversine, min_samples={DBSCAN_MIN_SAMPLES})"
        )
    else:
        headline = f"DBSCAN ({DBSCAN_EPS_KM:.1f} km Haversine) Classified All {total_cameras} Cameras as Noise (-1)"
        subtitle = f"No spatial clusters met min_samples={DBSCAN_MIN_SAMPLES} at {DBSCAN_EPS_KM:.1f} km Haversine radius"

    fig.suptitle(headline, fontsize=12.5, fontweight="bold", color="#111111")
    ax.set_title(
        subtitle,
        fontsize=9.8,
        color="#444444",
        pad=10,
    )

    output_path = output_dir / "dbscan_cluster_sizes.png"
    _save_static_figure(fig, output_path)
    return output_path


def build_kde_map(df: pd.DataFrame, output_dir: Path) -> Path:
    """Fit Gaussian KDE on camera coordinates and render normalized blue-to-red PyDeck map."""
    kde_df = df.copy()
    coords_lat_lon = kde_df[["latitude", "longitude"]].to_numpy(dtype=float)

    kde = KernelDensity(bandwidth=0.01, kernel="gaussian")
    kde.fit(coords_lat_lon)
    raw_density = np.exp(kde.score_samples(coords_lat_lon))

    d_min = float(np.min(raw_density))
    d_max = float(np.max(raw_density))
    density_norm = (
        (raw_density - d_min) / (d_max - d_min)
        if d_max > d_min
        else np.zeros_like(raw_density)
    )

    kde_df["density_norm"] = np.round(density_norm, 3)
    kde_df["density"] = np.round(raw_density, 2)
    kde_df["fill_color"] = [
        _interpolate_kde_rgb(val) for val in density_norm
    ]
    kde_df["radius_m"] = 180.0 + 180.0 * density_norm

    records = kde_df[
        ["camera_id", "location_en", "density", "density_norm", "radius_m", "fill_color", "position"]
    ].to_dict(orient="records")

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=records,
        id="kde-density",
        get_position="position",
        get_radius="radius_m",
        get_fill_color="fill_color",
        get_line_color=[25, 25, 25, 190],
        line_width_min_pixels=1,
        stroked=True,
        radius_min_pixels=6,
        radius_max_pixels=20,
        pickable=True,
        auto_highlight=True,
    )

    view_state = pdk.data_utils.compute_view(_coords_lon_lat(kde_df))
    tooltip = {
        "html": (
            "<b>Location:</b> {location_en}<br/>"
            "<b>Camera ID:</b> {camera_id}<br/>"
            "<b>KDE Density:</b> {density} (normalized: {density_norm})"
        ),
        "style": TOOLTIP_STYLE,
    }

    deck = pdk.Deck(
        layers=[layer],
        initial_view_state=view_state,
        map_style=CARTODB_POSITRON_STYLE,
        tooltip=tooltip,
    )
    return _save_deck(deck, output_dir / "bangkok_kde_map.html")


def generate_all(camera_csv: Path, spatial_csv: Path, output_dir: Path) -> list[Path]:
    """Run all Phase 2 spatial analyses and save outputs."""
    df = load_camera_spatial_data(camera_csv, spatial_csv)
    clustered_df = run_dbscan_clustering(df)
    return [
        build_traffic_map(df, output_dir),
        build_dbscan_map(clustered_df, output_dir),
        plot_dbscan_cluster_sizes(clustered_df, output_dir),
        build_kde_map(df, output_dir),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--camera-csv",
        type=Path,
        default=DEFAULT_CAMERA_CSV,
        help=f"Per-camera traffic summary CSV (default: {DEFAULT_CAMERA_CSV})",
    )
    parser.add_argument(
        "--spatial-csv",
        type=Path,
        default=DEFAULT_SPATIAL_CSV,
        help=f"Camera spatial metadata CSV (default: {DEFAULT_SPATIAL_CSV})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for generated Phase 2 outputs (default: {DEFAULT_OUTPUT_DIR})",
    )
    args = parser.parse_args()
    for path in (args.camera_csv, args.spatial_csv):
        if not path.is_file():
            raise FileNotFoundError(f"Required input file not found: {path}")

    outputs = generate_all(args.camera_csv, args.spatial_csv, args.output_dir)
    for path in outputs:
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
