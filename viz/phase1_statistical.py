"""Generate Phase 1 statistical visualizations from insight/results summaries."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import plotly.express as px


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = ROOT / "insight" / "results"
DEFAULT_OUTPUT_DIR = ROOT / "viz" / "outputs"

# Okabe-Ito color-blind-safe palette
OKABE_ITO = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "bluish_green": "#009E73",
    "reddish_purple": "#CC79A7",
    "sky_blue": "#56B4E9",
    "vermilion": "#D55E00",
    "grey": "#7F7F7F",
}

VEHICLE_ORDER = ["car", "motorcycle", "truck", "bus", "pickup"]
VEHICLE_LABELS = {
    "car": "Car",
    "motorcycle": "Motorcycle",
    "truck": "Truck",
    "bus": "Bus",
    "pickup": "Pickup",
    "total": "Total (All)",
}

FEATURE_LABELS = {
    "nearest_bts_dist_m": "Nearest BTS\nDistance (m)",
    "bts_within_500m": "BTS Stations\n<= 500 m (count)",
    "bts_within_1000m": "BTS Stations\n<= 1,000 m (count)",
    "bus_stops_within_300m": "Bus Stops\n<= 300 m (count)",
    "unique_bus_routes_300m": "Unique Bus Routes\n<= 300 m (count)",
}

IMPORTANCE_FEATURE_INFO = {
    "hour_cos": ("Time of day, cos (hour_cos)", "Time"),
    "hour_sin": ("Time of day, sin (hour_sin)", "Time"),
    "day_of_week": ("Day of week (day_of_week)", "Time"),
    "unique_bus_routes_300m": ("Bus routes <= 300 m (unique_bus_routes_300m)", "Transit / Spatial"),
    "nearest_bts_dist_m": ("Nearest BTS distance, m (nearest_bts_dist_m)", "Transit / Spatial"),
    "bus_stops_within_300m": ("Bus stops <= 300 m (bus_stops_within_300m)", "Transit / Spatial"),
    "bts_within_1000m": ("BTS stations <= 1,000 m (bts_within_1000m)", "Transit / Spatial"),
    "bts_within_500m": ("BTS stations <= 500 m (bts_within_500m)", "Transit / Spatial"),
    "bts_line": ("Nearest BTS line (bts_line)", "Transit / Spatial"),
    "nearest_bts_station": ("Nearest BTS station (nearest_bts_station)", "Transit / Spatial"),
    "is_raining": ("Rain indicator (is_raining)", "Weather"),
    "weather_code": ("Weather code (weather_code)", "Weather"),
    "precipitation": ("Precipitation (precipitation)", "Weather"),
}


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


def _format_count(value: float) -> str:
    """Format vehicle counts with 2 decimals for >= 0.5 and 3 decimals for small classes."""
    return f"{value:.2f}" if value >= 0.5 else f"{value:.3f}"


def plot_hourly_composition(input_dir: Path, output_dir: Path) -> Path:
    """Create interactive Plotly Express stacked bar chart of hourly vehicle composition."""
    df = pd.read_csv(input_dir / "traffic_by_hour.csv").sort_values("hour")
    df["hour_label"] = df["hour"].astype(int).map(lambda h: f"{h:02d}:00")

    mean_cols = [f"mean_{vehicle}" for vehicle in VEHICLE_ORDER]
    long_df = df.melt(
        id_vars=["hour", "hour_label", "image_count", "mean_total"],
        value_vars=mean_cols,
        var_name="raw_class",
        value_name="mean_count",
    )
    raw_to_label = {f"mean_{vehicle}": VEHICLE_LABELS[vehicle] for vehicle in VEHICLE_ORDER}
    long_df["vehicle_class"] = long_df["raw_class"].map(raw_to_label)

    color_map = {
        "Car": OKABE_ITO["blue"],
        "Motorcycle": OKABE_ITO["orange"],
        "Truck": OKABE_ITO["bluish_green"],
        "Bus": OKABE_ITO["reddish_purple"],
        "Pickup": OKABE_ITO["sky_blue"],
    }

    peak_row = df.loc[df["mean_total"].idxmax()]
    title_text = (
        f"Vehicle Volume Peaks at {int(peak_row['hour']):02d}:00 "
        f"({peak_row['mean_total']:.2f} vehicles/image), Led by Cars and Motorcycles"
        "<br><sup>Mean YOLO detections per CCTV image by hour (06:00–21:00); "
        "counts fall sharply after 18:00</sup>"
    )

    fig = px.bar(
        long_df,
        x="hour_label",
        y="mean_count",
        color="vehicle_class",
        category_orders={
            "hour_label": df["hour_label"].tolist(),
            "vehicle_class": [VEHICLE_LABELS[v] for v in VEHICLE_ORDER],
        },
        color_discrete_map=color_map,
        hover_data={
            "hour_label": True,
            "vehicle_class": True,
            "mean_count": ":.3f",
            "mean_total": ":.2f",
            "image_count": ":,",
        },
        labels={
            "hour_label": "Hour of Day (24-hour local time, Bangkok)",
            "mean_count": "Mean Vehicle Count (vehicles / image)",
            "vehicle_class": "Vehicle Class",
            "mean_total": "Hourly Mean Total (vehicles / image)",
            "image_count": "Sample Size (images)",
        },
        title=title_text,
        template="plotly_white",
    )
    fig.update_layout(
        barmode="stack",
        legend_title_text="Vehicle Class",
        title_x=0.02,
        margin={"t": 95, "b": 70, "l": 70, "r": 30},
        font={"size": 13},
    )
    fig.update_xaxes(title_text="Hour of Day (24-hour local time, Bangkok)")
    fig.update_yaxes(title_text="Mean Vehicle Count (vehicles / image)", rangemode="tozero")

    output_path = output_dir / "hourly_composition.html"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(output_path, include_plotlyjs=True)
    return output_path


def plot_rain_comparison(input_dir: Path, output_dir: Path) -> Path:
    """Create Matplotlib grouped bar chart comparing dry vs. rainy vehicle means."""
    df = pd.read_csv(input_dir / "traffic_by_rain.csv")
    normalized_rain = df["is_raining"].astype("string").str.strip().str.lower()
    df["is_raining_key"] = np.where(
        normalized_rain.isin({"true", "1", "1.0"}),
        1.0,
        np.where(normalized_rain.isin({"false", "0", "0.0"}), 0.0, np.nan),
    )
    indexed = df.set_index("is_raining_key")
    dry_row = indexed.loc[0.0]
    rain_row = indexed.loc[1.0]

    categories = [*VEHICLE_ORDER, "total"]
    dry_vals = [float(dry_row[f"mean_{cat}"]) for cat in categories]
    rain_vals = [float(rain_row[f"mean_{cat}"]) for cat in categories]
    labels = [VEHICLE_LABELS[cat] for cat in categories]

    x = np.arange(len(categories), dtype=float)
    # Put extra horizontal gap before "Total (All)" to visually separate component vs. sum
    x[-1] += 0.25
    bar_width = 0.36
    offset = 0.20

    fig, ax = plt.subplots(figsize=(11.5, 6.2), constrained_layout=True)
    fig.patch.set_facecolor("white")
    _style_static_axes(ax, grid_axis="y")

    dry_bars = ax.bar(
        x - offset,
        dry_vals,
        width=bar_width,
        color=OKABE_ITO["orange"],
        edgecolor="#222222",
        linewidth=0.6,
        label=f"Dry (is_raining = 0.0; n = {int(dry_row['image_count']):,} images)",
    )
    rain_bars = ax.bar(
        x + offset,
        rain_vals,
        width=bar_width,
        color=OKABE_ITO["blue"],
        edgecolor="#222222",
        linewidth=0.6,
        label=f"Rainy (is_raining = 1.0; n = {int(rain_row['image_count']):,} images)",
    )

    max_height = max(max(dry_vals), max(rain_vals))
    ax.set_ylim(0, max_height * 1.24)

    for idx, (d_bar, r_bar, d_val, r_val) in enumerate(zip(dry_bars, rain_bars, dry_vals, rain_vals)):
        ax.text(
            d_bar.get_x() + d_bar.get_width() / 2,
            d_val + max_height * 0.012,
            _format_count(d_val),
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#222222",
        )
        ax.text(
            r_bar.get_x() + r_bar.get_width() / 2,
            r_val + max_height * 0.012,
            _format_count(r_val),
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#222222",
        )
        pct_diff = ((r_val - d_val) / d_val) * 100 if d_val > 0 else 0.0
        pair_top = max(d_val, r_val)
        ax.text(
            x[idx],
            pair_top + max_height * 0.068,
            f"({pct_diff:+.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=OKABE_ITO["blue"] if pct_diff >= 0 else OKABE_ITO["vermilion"],
        )

    ax.axvline(x[-1] - 0.625, color="#666666", linestyle=":", linewidth=1.1)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5)
    ax.set_xlabel("Vehicle Category", fontsize=11, labelpad=8)
    ax.set_ylabel("Mean Vehicle Count (vehicles / image)", fontsize=11, labelpad=8)

    dry_total = float(dry_row["mean_total"])
    rain_total = float(rain_row["mean_total"])
    total_pct = ((rain_total - dry_total) / dry_total) * 100 if dry_total > 0 else 0.0
    fig.suptitle(
        f"Rainy Intervals Average {total_pct:+.1f}% More Vehicles Across All Classes ({rain_total:.2f} vs. {dry_total:.2f})",
        fontsize=13.5,
        fontweight="bold",
        color="#111111",
    )
    ax.set_title(
        "Mean YOLO detections per image in dry vs. rainy conditions (relative change shown above each pair)",
        fontsize=10.2,
        color="#444444",
        pad=10,
    )
    ax.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", loc="upper left", fontsize=9.5)

    output_path = output_dir / "rain_comparison.png"
    _save_static_figure(fig, output_path)
    return output_path


def plot_transit_correlations(input_dir: Path, output_dir: Path) -> Path:
    """Create Matplotlib annotated heatmap of camera-level Spearman correlations."""
    df = pd.read_csv(input_dir / "transit_correlations.csv")

    row_order = [*VEHICLE_ORDER, "total"]
    col_order = list(FEATURE_LABELS.keys())

    pivot = df.pivot(index="vehicle_type", columns="feature", values="spearman_rho")
    pivot = pivot.loc[row_order, col_order]
    matrix = pivot.to_numpy(dtype=float)

    n_cameras = int(df["camera_count"].iloc[0])

    fig, ax = plt.subplots(figsize=(10.5, 6.2), constrained_layout=True)
    fig.patch.set_facecolor("white")

    cmap = matplotlib.colormaps["RdBu"]
    vmax = max(0.32, float(np.nanmax(np.abs(matrix))) * 1.15)
    im = ax.imshow(matrix, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(np.arange(len(col_order)))
    ax.set_xticklabels([FEATURE_LABELS[col] for col in col_order], fontsize=9.5)
    ax.set_yticks(np.arange(len(row_order)))
    ax.set_yticklabels([VEHICLE_LABELS[row] for row in row_order], fontsize=10.5)

    # Separate component vehicle rows from "Total (All)"
    ax.axhline(len(VEHICLE_ORDER) - 0.5, color="#222222", linewidth=1.3)

    # Subtle grid borders between cells
    ax.set_xticks(np.arange(-0.5, len(col_order), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_order), 1), minor=True)
    ax.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=1.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    norm = Normalize(vmin=-vmax, vmax=vmax)
    for row_idx in range(matrix.shape[0]):
        for col_idx in range(matrix.shape[1]):
            val = matrix[row_idx, col_idx]
            r, g, b, _ = cmap(norm(val))
            # Choose dark or light annotation text from perceived background luminance
            luminance = 0.299 * r + 0.587 * g + 0.114 * b
            text_color = "#FFFFFF" if luminance < 0.54 else "#111111"
            ax.text(
                col_idx,
                row_idx,
                f"{val:+.3f}",
                ha="center",
                va="center",
                fontsize=9.8,
                fontweight="bold" if row_idx == len(row_order) - 1 else "normal",
                color=text_color,
            )

    cbar = fig.colorbar(im, ax=ax, shrink=0.90, pad=0.03)
    cbar.set_label("Spearman Rank Correlation (rho, unitless)", fontsize=10, labelpad=8)

    ax.set_xlabel("Spatial Transit Access Feature", fontsize=11, labelpad=8)
    ax.set_ylabel("Vehicle Class", fontsize=11, labelpad=8)

    fig.suptitle(
        "Closer BTS Stations and Denser Bus Routes Correlate With More Cars, Buses, and Motorcycles",
        fontsize=12.8,
        fontweight="bold",
        color="#111111",
    )
    ax.set_title(
        f"Camera-level Spearman rho between per-camera mean vehicle counts and transit access (n = {n_cameras} cameras)",
        fontsize=10.0,
        color="#444444",
        pad=10,
    )

    output_path = output_dir / "transit_correlations.png"
    _save_static_figure(fig, output_path)
    return output_path


def plot_feature_importance(input_dir: Path, output_dir: Path) -> Path:
    """Create Matplotlib horizontal bar chart of Random Forest permutation importance."""
    df = pd.read_csv(input_dir / "feature_importance.csv").sort_values(
        "mae_increase_when_shuffled", ascending=True
    )

    domain_colors = {
        "Time": OKABE_ITO["blue"],
        "Transit / Spatial": OKABE_ITO["bluish_green"],
        "Weather": OKABE_ITO["orange"],
    }

    y_labels: list[str] = []
    bar_colors: list[str] = []
    for feat in df["feature"]:
        label, domain = IMPORTANCE_FEATURE_INFO.get(feat, (feat, "Transit / Spatial"))
        y_labels.append(label)
        bar_colors.append(domain_colors[domain])

    values = df["mae_increase_when_shuffled"].to_numpy(dtype=float)
    stds = df["std"].to_numpy(dtype=float)
    y_pos = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(11.2, 6.8), constrained_layout=True)
    fig.patch.set_facecolor("white")
    _style_static_axes(ax, grid_axis="x")

    ax.barh(
        y_pos,
        values,
        xerr=stds,
        color=bar_colors,
        edgecolor="#222222",
        linewidth=0.6,
        height=0.68,
        error_kw={"ecolor": "#222222", "elinewidth": 1.1, "capsize": 3, "capthick": 1.0},
    )
    ax.axvline(0.0, color="#333333", linewidth=1.0)

    max_right = float(np.max(values + stds))
    min_left = float(np.min(values - stds))
    ax.set_xlim(min(-0.04, min_left - 0.03), max_right + 0.17)

    for idx, (val, err) in enumerate(zip(values, stds)):
        label_x = max(val, 0.0) + err + 0.010
        ax.text(
            label_x,
            y_pos[idx],
            f"{val:+.3f} ± {err:.3f}",
            ha="left",
            va="center",
            fontsize=8.6,
            color="#222222",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=9.5)
    ax.set_xlabel(
        "Permutation Importance: Mean MAE Increase When Shuffled (vehicles / image)",
        fontsize=10.8,
        labelpad=8,
    )
    ax.set_ylabel("Random Forest Input Feature", fontsize=10.8, labelpad=8)

    legend_handles = [
        Patch(facecolor=color, edgecolor="#222222", linewidth=0.6, label=domain)
        for domain, color in domain_colors.items()
    ]
    ax.legend(
        handles=legend_handles,
        title="Feature Group",
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        loc="lower right",
        fontsize=9.3,
    )

    fig.suptitle(
        "Time of Day and Nearby Transit Density Drive Held-Out Predictions; Weather Adds Near Zero",
        fontsize=12.8,
        fontweight="bold",
        color="#111111",
    )
    ax.set_title(
        "Random Forest permutation importance (± 1 SD, n_repeats = 3) evaluated on unseen test cameras",
        fontsize=10.0,
        color="#444444",
        pad=10,
    )

    output_path = output_dir / "feature_importance.png"
    _save_static_figure(fig, output_path)
    return output_path


def generate_all(input_dir: Path, output_dir: Path) -> list[Path]:
    """Generate all four Phase 1 statistical charts."""
    return [
        plot_hourly_composition(input_dir, output_dir),
        plot_rain_comparison(input_dir, output_dir),
        plot_transit_correlations(input_dir, output_dir),
        plot_feature_importance(input_dir, output_dir),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Directory containing insight result CSVs (default: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for generated Phase 1 visualizations (default: {DEFAULT_OUTPUT_DIR})",
    )
    args = parser.parse_args()
    if not args.input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {args.input_dir}")

    outputs = generate_all(args.input_dir, args.output_dir)
    for path in outputs:
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
