"""Generate Phase 3 network analysis metrics, static charts, and interactive PyVis graph."""

from __future__ import annotations

import argparse
import io
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch
import networkx as nx
import numpy as np
import pandas as pd
from pyvis.network import Network


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CAMERA_CSV = ROOT / "insight" / "results" / "traffic_by_camera.csv"
DEFAULT_SPATIAL_CSV = ROOT / "scraped_data" / "cctv_spatial_features.csv"
DEFAULT_OUTPUT_DIR = ROOT / "viz" / "outputs"

EARTH_RADIUS_KM = 6371.0
MAX_PROXIMITY_KM = 1.2
MAX_BTS_HUB_DIST_M = 1000.0
MIN_DIST_FOR_WEIGHT_KM = 0.1

# Okabe-Ito color-blind-safe hex palette
BTS_LINE_HEX = {
    "เส้นทางรถไฟฟ้าบีทีเอส สายสุขุมวิท (สีเขียวอ่อน)": "#009E73",
    "เส้นทางรถไฟฟ้าบีทีเอส สายสีลม (สีเขียวเข้ม)": "#0072B2",
    "เส้นทางรถไฟฟ้า สายสีทอง": "#E69F00",
}
BTS_LINE_SHORT = {
    "เส้นทางรถไฟฟ้าบีทีเอส สายสุขุมวิท (สีเขียวอ่อน)": "Sukhumvit Line",
    "เส้นทางรถไฟฟ้าบีทีเอส สายสีลม (สีเขียวเข้ม)": "Silom Line",
    "เส้นทางรถไฟฟ้า สายสีทอง": "Gold Line",
}
DEFAULT_LINE_HEX = "#7F7F7F"

# 12 distinct color-blind-friendly hex colors (Paul Tol qualitative palette)
COMMUNITY_HEX_PALETTE = [
    "#0077BB",  # Cobalt blue
    "#EE7733",  # Bright orange
    "#117733",  # Forest green
    "#CC3311",  # Crimson red
    "#AA4499",  # Purple
    "#44AA99",  # Teal
    "#DDCC77",  # Sand gold
    "#88CCEE",  # Sky cyan
    "#332288",  # Indigo
    "#CC6677",  # Rose
    "#882255",  # Wine
    "#999933",  # Olive
]


def load_camera_nodes(camera_csv: Path, spatial_csv: Path) -> pd.DataFrame:
    """Merge per-camera traffic metrics with selected spatial coordinates on camera_id."""
    camera_df = pd.read_csv(camera_csv)
    spatial_cols = ["camera_id", "location_en", "latitude", "longitude"]
    spatial_df = pd.read_csv(spatial_csv, usecols=spatial_cols)

    merged = camera_df.merge(
        spatial_df,
        on="camera_id",
        how="inner",
        validate="one_to_one",
    )
    merged["camera_id"] = pd.to_numeric(merged["camera_id"], errors="coerce").astype(int)
    merged["latitude"] = pd.to_numeric(merged["latitude"], errors="coerce")
    merged["longitude"] = pd.to_numeric(merged["longitude"], errors="coerce")
    merged["mean_vehicles"] = pd.to_numeric(merged["mean_vehicles"], errors="coerce")
    merged["unique_bus_routes_300m"] = pd.to_numeric(
        merged["unique_bus_routes_300m"], errors="coerce"
    ).fillna(0)
    merged["nearest_bts_dist_m"] = pd.to_numeric(
        merged["nearest_bts_dist_m"], errors="coerce"
    )
    merged = merged.dropna(subset=["latitude", "longitude", "mean_vehicles"]).copy()

    station_col = "bts_station" if "bts_station" in merged.columns else "nearest_bts_station"
    merged["bts_station_id"] = merged[station_col].fillna("Unknown").astype(str).str.strip()

    for col in ["location_en", "bts_station_name", "bts_line"]:
        merged[col] = merged[col].fillna("N/A").astype(str)

    return merged.sort_values("camera_id").reset_index(drop=True)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two lat/lon points."""
    phi1, lam1, phi2, lam2 = map(math.radians, (lat1, lon1, lat2, lon2))
    dphi = phi2 - phi1
    dlam = lam2 - lam1
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def build_camera_graph(df: pd.DataFrame) -> nx.Graph:
    """Build undirected CCTV proximity & shared BTS-hub graph."""
    graph = nx.Graph()
    records = df.to_dict(orient="records")

    for row in records:
        cam_id = int(row["camera_id"])
        graph.add_node(
            cam_id,
            location_en=str(row["location_en"]),
            bts_station_name=str(row["bts_station_name"]),
            bts_station_id=str(row["bts_station_id"]),
            bts_line=str(row["bts_line"]),
            mean_vehicles=float(row["mean_vehicles"]),
            unique_bus_routes_300m=int(row["unique_bus_routes_300m"]),
            nearest_bts_dist_m=float(row["nearest_bts_dist_m"]),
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
            dist_km = haversine_km(
                float(u["latitude"]),
                float(u["longitude"]),
                float(v["latitude"]),
                float(v["longitude"]),
            )
            near_corridor = dist_km <= MAX_PROXIMITY_KM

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
                graph.add_edge(
                    u_id,
                    v_id,
                    weight=float(weight),
                    distance_km=float(round(dist_km, 4)),
                    link_type=(
                        "both"
                        if (near_corridor and shared_bts_hub)
                        else ("corridor" if near_corridor else "bts_hub")
                    ),
                )

    return graph


def _compute_eigenvector_centrality(graph: nx.Graph) -> dict[int, float]:
    """Compute eigenvector centrality robustly even when components are disconnected."""
    if graph.number_of_edges() == 0:
        return {node: 0.0 for node in graph.nodes()}
    try:
        return nx.eigenvector_centrality(graph, max_iter=2000, tol=1e-6)
    except nx.PowerIterationFailedConvergence:
        return nx.eigenvector_centrality_numpy(graph)


def compute_network_metrics(graph: nx.Graph) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Detect communities, compute node centralities, and summarize global graph stats."""
    raw_communities = nx.community.greedy_modularity_communities(graph, weight="weight")
    sorted_communities = sorted(raw_communities, key=lambda c: (-len(c), min(c)))
    node_to_community: dict[int, int] = {}
    for comm_id, members in enumerate(sorted_communities):
        for node in members:
            node_to_community[int(node)] = comm_id

    degree_map = dict(graph.degree())
    degree_cent = nx.degree_centrality(graph)
    closeness_cent = nx.closeness_centrality(graph)
    betweenness_cent = nx.betweenness_centrality(graph)
    eigenvector_cent = _compute_eigenvector_centrality(graph)

    rows = []
    for node_id, attrs in graph.nodes(data=True):
        cam_id = int(node_id)
        rows.append(
            {
                "camera_id": cam_id,
                "location_en": attrs["location_en"],
                "bts_station_name": attrs["bts_station_name"],
                "bts_line": attrs["bts_line"],
                "mean_vehicles": round(float(attrs["mean_vehicles"]), 4),
                "community": int(node_to_community[cam_id]),
                "degree": int(degree_map[cam_id]),
                "degree_centrality": float(degree_cent[cam_id]),
                "closeness_centrality": float(closeness_cent[cam_id]),
                "betweenness_centrality": float(betweenness_cent[cam_id]),
                "eigenvector_centrality": float(eigenvector_cent[cam_id]),
            }
        )

    metrics_df = pd.DataFrame(rows).sort_values(
        ["betweenness_centrality", "degree", "camera_id"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    components = list(nx.connected_components(graph))
    largest_cc = max(components, key=len)
    lcc_subgraph = graph.subgraph(largest_cc)
    lcc_avg_path = (
        nx.average_shortest_path_length(lcc_subgraph)
        if lcc_subgraph.number_of_nodes() > 1
        else 0.0
    )

    summary = {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "avg_clustering": float(nx.average_clustering(graph)),
        "lcc_nodes": len(largest_cc),
        "lcc_avg_path_length": float(lcc_avg_path),
        "n_components": len(components),
        "n_communities": len(sorted_communities),
        "mean_degree": float(np.mean(list(degree_map.values()))),
    }
    return metrics_df, summary


def save_network_metrics_csv(metrics_df: pd.DataFrame, output_dir: Path) -> Path:
    """Save required per-camera network metrics table sorted by betweenness descending."""
    output_cols = [
        "camera_id",
        "location_en",
        "bts_line",
        "mean_vehicles",
        "community",
        "degree",
        "degree_centrality",
        "closeness_centrality",
        "betweenness_centrality",
        "eigenvector_centrality",
    ]
    output_path = output_dir / "network_metrics.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_df[output_cols].to_csv(output_path, index=False, encoding="utf-8")
    return output_path


def _style_static_axes(ax: Axes, grid_axis: str = "y") -> None:
    """Apply clean publication styling to a Matplotlib Axes object."""
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#444444")
    ax.spines["bottom"].set_color("#444444")
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.6, alpha=0.35, color="#888888")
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


def plot_degree_distribution(
    metrics_df: pd.DataFrame,
    summary: dict[str, float | int],
    output_dir: Path,
) -> Path:
    """Create Matplotlib OO plot of degree distribution P(k) with summary network stats."""
    n_nodes = int(summary["nodes"])
    degree_counts = metrics_df["degree"].value_counts().sort_index()
    degrees = degree_counts.index.to_numpy(dtype=int)
    counts = degree_counts.to_numpy(dtype=int)
    probs = counts / float(max(n_nodes, 1))

    fig_width = max(11.2, 0.55 * len(degrees) + 2.0)
    fig, ax = plt.subplots(figsize=(fig_width, 6.0), constrained_layout=True)
    fig.patch.set_facecolor("white")
    _style_static_axes(ax, grid_axis="y")

    bars = ax.bar(
        degrees,
        probs,
        width=0.72,
        color="#0072B2",
        edgecolor="#222222",
        linewidth=0.65,
    )

    mean_k = float(summary["mean_degree"])
    ax.axvline(mean_k, color="#D55E00", linestyle="--", linewidth=1.6, label=f"Mean degree <k> = {mean_k:.2f}")

    max_prob = float(np.max(probs)) if len(probs) else 0.1
    ax.set_ylim(0, max_prob * 1.32)

    for bar, prob, count in zip(bars, probs, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            prob + max_prob * 0.02,
            f"{prob:.2f}\n(n={count})",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#222222",
        )

    stats_text = (
        f"Network Summary\n"
        f"Nodes (N): {int(summary['nodes'])}\n"
        f"Edges (L): {int(summary['edges'])}\n"
        f"Components: {int(summary['n_components'])} (LCC = {int(summary['lcc_nodes'])})\n"
        f"Avg. Clustering: {float(summary['avg_clustering']):.3f}\n"
        f"LCC Avg. Path Length: {float(summary['lcc_avg_path_length']):.2f}"
    )

    # Place summary callout on whichever upper corner has lower peak bar density
    peak_k = int(degrees[int(np.argmax(probs))]) if len(degrees) else 0
    midpoint_k = 0.5 * (float(degrees.min()) + float(degrees.max())) if len(degrees) else 0.0
    box_on_right = peak_k <= midpoint_k
    ax.text(
        0.98 if box_on_right else 0.02,
        0.96,
        stats_text,
        transform=ax.transAxes,
        ha="right" if box_on_right else "left",
        va="top",
        fontsize=9.2,
        color="#111111",
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "#F8F9FA", "edgecolor": "#CCCCCC"},
    )
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        loc="upper left" if box_on_right else "upper right",
        fontsize=9.5,
    )

    ax.set_xticks(degrees)
    ax.set_xlabel("Node Degree k (connected neighboring cameras)", fontsize=11, labelpad=8)
    ax.set_ylabel("Probability P(k) (fraction of cameras)", fontsize=11, labelpad=8)

    fig.suptitle(
        f"CCTV Proximity Network Links {int(summary['lcc_nodes'])}/{n_nodes} Cameras in Its Main Component (Mean k = {mean_k:.1f})",
        fontsize=12.8,
        fontweight="bold",
        color="#111111",
    )
    ax.set_title(
        f"Degree distribution P(k) for 1.2 km corridor & shared-BTS links (L = {int(summary['edges'])}, avg clustering = {float(summary['avg_clustering']):.3f})",
        fontsize=10.0,
        color="#444444",
        pad=10,
    )

    output_path = output_dir / "network_degree_distribution.png"
    _save_static_figure(fig, output_path)
    return output_path


def _short_label(camera_id: int, location_en: str, max_len: int = 23) -> str:
    """Format compact y-axis label from camera ID and English intersection name."""
    clean_loc = location_en.strip()
    if len(clean_loc) > max_len:
        clean_loc = clean_loc[: max_len - 3].rstrip() + "..."
    return f"Cam {camera_id} ({clean_loc})"


def plot_top_centrality(metrics_df: pd.DataFrame, output_dir: Path) -> Path:
    """Create Matplotlib OO 2x2 horizontal bar subplot comparing Top 10 centrality cameras."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    fig.patch.set_facecolor("white")
    layout_engine = fig.get_layout_engine() if hasattr(fig, "get_layout_engine") else None
    if layout_engine is not None and hasattr(layout_engine, "set"):
        # Reserve top 12% for suptitle and shared BTS-line legend
        layout_engine.set(rect=(0.0, 0.0, 1.0, 0.88))

    panels = [
        ("degree_centrality", "Top 10 by Degree Centrality (Local Neighbors)"),
        ("closeness_centrality", "Top 10 by Closeness Centrality (Network Reach)"),
        ("betweenness_centrality", "Top 10 by Betweenness Centrality (Corridor Bridges)"),
        ("eigenvector_centrality", "Top 10 by Eigenvector Centrality (Core Hubs)"),
    ]

    for ax, (col, panel_title) in zip(axes.flat, panels):
        _style_static_axes(ax, grid_axis="x")
        top10 = metrics_df.sort_values([col, "camera_id"], ascending=[False, True]).head(10)
        # Reverse order so highest score appears at top of horizontal bar plot
        plot_df = top10.iloc[::-1].reset_index(drop=True)

        y_pos = np.arange(len(plot_df))
        values = plot_df[col].to_numpy(dtype=float)
        colors = [BTS_LINE_HEX.get(line, DEFAULT_LINE_HEX) for line in plot_df["bts_line"]]
        y_labels = [
            _short_label(int(cid), str(loc))
            for cid, loc in zip(plot_df["camera_id"], plot_df["location_en"])
        ]

        bars = ax.barh(
            y_pos,
            values,
            color=colors,
            edgecolor="#222222",
            linewidth=0.6,
            height=0.68,
        )

        max_val = float(np.max(values)) if len(values) and float(np.max(values)) > 0 else 1.0
        ax.set_xlim(0.0, max_val * 1.24)

        for bar, val, veh in zip(bars, values, plot_df["mean_vehicles"]):
            ax.text(
                val + max_val * 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.3f} ({veh:.1f}/img)",
                ha="left",
                va="center",
                fontsize=8.2,
                color="#222222",
            )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(y_labels, fontsize=8.8)
        ax.set_xlabel("Centrality Score (unitless)", fontsize=9.8)
        ax.set_title(panel_title, fontsize=11.0, fontweight="bold", color="#111111", pad=8)

    legend_handles = [
        Patch(facecolor=color, edgecolor="#222222", linewidth=0.6, label=BTS_LINE_SHORT[raw_line])
        for raw_line, color in BTS_LINE_HEX.items()
    ]
    fig.legend(
        handles=legend_handles,
        title="Nearest BTS Line",
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=len(legend_handles),
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=9.6,
    )

    top_betw = metrics_df.sort_values("betweenness_centrality", ascending=False).iloc[0]
    top_deg = metrics_df.sort_values("degree_centrality", ascending=False).iloc[0]
    fig.suptitle(
        f"Camera {int(top_betw['camera_id'])} Acts as Top Corridor Bridge (Betweenness = {top_betw['betweenness_centrality']:.3f}); "
        f"Camera {int(top_deg['camera_id'])} Leads Local Connectivity (Degree = {top_deg['degree_centrality']:.3f})",
        y=0.985,
        fontsize=13.0,
        fontweight="bold",
        color="#111111",
    )

    output_path = output_dir / "network_top_centrality.png"
    _save_static_figure(fig, output_path)
    return output_path


def build_pyvis_network(
    graph: nx.Graph,
    metrics_df: pd.DataFrame,
    output_dir: Path,
) -> Path:
    """Create interactive PyVis HTML network colored by community and sized by betweenness."""
    net = Network(
        height="780px",
        width="100%",
        bgcolor="#FFFFFF",
        font_color="#111111",
        notebook=False,
        cdn_resources="in_line",
    )
    net.barnes_hut(
        gravity=-3500,
        central_gravity=0.25,
        spring_length=120,
        spring_strength=0.04,
        damping=0.12,
    )

    max_betw = float(metrics_df["betweenness_centrality"].max())
    max_betw = max_betw if max_betw > 0 else 1.0

    for row in metrics_df.itertuples(index=False):
        cam_id = int(row.camera_id)
        comm_id = int(row.community)
        color = COMMUNITY_HEX_PALETTE[comm_id % len(COMMUNITY_HEX_PALETTE)]
        norm_betw = float(row.betweenness_centrality) / max_betw
        node_size = 12.0 + 34.0 * norm_betw

        hover_title = (
            f"Camera {cam_id} — {row.location_en}\n"
            f"Nearest BTS: {row.bts_station_name}\n"
            f"Community: {comm_id} | Mean Vehicles: {row.mean_vehicles:.2f} veh/img\n"
            f"Degree Centrality: {row.degree_centrality:.3f} (k={row.degree})\n"
            f"Closeness Centrality: {row.closeness_centrality:.3f}\n"
            f"Betweenness Centrality: {row.betweenness_centrality:.3f}\n"
            f"Eigenvector Centrality: {row.eigenvector_centrality:.3f}"
        )

        net.add_node(
            cam_id,
            label=str(cam_id),
            title=hover_title,
            size=node_size,
            color={
                "background": color,
                "border": "#222222",
                "highlight": {"background": color, "border": "#000000"},
            },
            borderWidth=1.4,
        )

    for u, v, edge_attrs in graph.edges(data=True):
        weight = float(edge_attrs.get("weight", 1.0))
        scaled_width = float(np.clip(0.8 + 0.55 * weight, 0.8, 6.0))
        dist_km = float(edge_attrs.get("distance_km", 0.0))
        net.add_edge(
            int(u),
            int(v),
            width=scaled_width,
            color="rgba(120, 120, 120, 0.45)",
            title=f"Distance: {dist_km:.2f} km | Weight: {weight:.2f} | Link: {edge_attrs.get('link_type', 'proximity')}",
        )

    output_path = output_dir / "bangkok_cctv_network.html"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(net, "generate_html"):
        html = net.generate_html()
        output_path.write_text(html, encoding="utf-8")
    else:
        net.save_graph(str(output_path))
    return output_path


def generate_all(camera_csv: Path, spatial_csv: Path, output_dir: Path) -> list[Path]:
    """Build camera proximity graph, compute network metrics, and generate Phase 3 outputs."""
    df = load_camera_nodes(camera_csv, spatial_csv)
    graph = build_camera_graph(df)
    metrics_df, summary = compute_network_metrics(graph)
    print(
        f"Network built: {summary['nodes']} nodes, {summary['edges']} edges, "
        f"{summary['n_components']} components, {summary['n_communities']} communities "
        f"(LCC={summary['lcc_nodes']}, avg clustering={summary['avg_clustering']:.3f}, "
        f"LCC avg path={summary['lcc_avg_path_length']:.2f})."
    )
    return [
        save_network_metrics_csv(metrics_df, output_dir),
        plot_degree_distribution(metrics_df, summary, output_dir),
        plot_top_centrality(metrics_df, output_dir),
        build_pyvis_network(graph, metrics_df, output_dir),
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
        help=f"Directory for generated Phase 3 outputs (default: {DEFAULT_OUTPUT_DIR})",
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
