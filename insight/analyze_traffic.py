"""Explore associations between vehicle counts, time, weather, and transit access."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "scraped_data" / "final_integrated_traffic_dataset.csv"
DEFAULT_BTS_STATIONS = ROOT / "scraped_data" / "scraped_bts_raw.csv"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results"

VEHICLE_COLUMNS = ["car", "pickup", "motorcycle", "bus", "truck", "total"]
REQUIRED_COLUMNS = {
    "camera_id",
    "timestamp",
    *VEHICLE_COLUMNS,
    "nearest_bts_station",
    "precipitation",
    "weather_code",
    "is_raining",
    "nearest_bts_dist_m",
    "bts_within_500m",
    "bts_within_1000m",
    "bus_stops_within_300m",
    "unique_bus_routes_300m",
}
SPATIAL_COLUMNS = [
    "nearest_bts_dist_m",
    "bts_within_500m",
    "bts_within_1000m",
    "bus_stops_within_300m",
    "unique_bus_routes_300m",
]


def parse_bool(values: pd.Series) -> pd.Series:
    """Convert common CSV boolean spellings to numeric 0/1 values."""
    normalized = values.astype("string").str.strip().str.lower()
    return normalized.map(
        {"true": 1.0, "1": 1.0, "yes": 1.0, "false": 0.0, "0": 0.0, "no": 0.0}
    )


def load_data(path: Path, bts_stations_path: Path) -> tuple[pd.DataFrame, int]:
    data = pd.read_csv(path, low_memory=False)
    missing = REQUIRED_COLUMNS.difference(data.columns)
    if missing:
        raise ValueError(f"Input is missing required columns: {', '.join(sorted(missing))}")

    original_rows = len(data)
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    for column in VEHICLE_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=["timestamp", "camera_id", *VEHICLE_COLUMNS])
    data = data.loc[data[VEHICLE_COLUMNS].ge(0).all(axis=1)].copy()
    if data["camera_id"].nunique() < 2:
        raise ValueError("At least two cameras are required for camera-held-out evaluation.")

    numeric_columns = [
        "precipitation",
        "weather_code",
        *SPATIAL_COLUMNS,
    ]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data["is_raining"] = parse_bool(data["is_raining"])
    stations = pd.read_csv(
        bts_stations_path, usecols=["idstation", "name", "btsline"]
    )
    stations["idstation"] = stations["idstation"].astype("string").str.strip()
    stations["btsline"] = stations["btsline"].astype("string").str.strip()
    stations["name"] = stations["name"].astype("string").str.strip()
    data["nearest_bts_station"] = data["nearest_bts_station"].astype("string").str.strip()
    data = data.merge(
        stations.rename(
            columns={
                "idstation": "nearest_bts_station",
                "name": "bts_station_name",
                "btsline": "bts_line",
            }
        ),
        on="nearest_bts_station",
        how="left",
        validate="many_to_one",
    )
    data["nearest_bts_station"] = data["nearest_bts_station"].fillna("Unknown")
    data["bts_station_name"] = data["bts_station_name"].fillna("Unknown")
    data["bts_line"] = data["bts_line"].fillna("Unknown")
    data["hour"] = data["timestamp"].dt.hour + data["timestamp"].dt.minute / 60
    data["hour_sin"] = np.sin(2 * np.pi * data["hour"] / 24)
    data["hour_cos"] = np.cos(2 * np.pi * data["hour"] / 24)
    data["day_of_week"] = data["timestamp"].dt.day_name()
    data["weather_code"] = data["weather_code"].astype("Int64").astype("string")
    return data, original_rows - len(data)


def make_model() -> Pipeline:
    numeric_features = [
        "hour_sin",
        "hour_cos",
        "precipitation",
        "is_raining",
        *SPATIAL_COLUMNS,
    ]
    categorical_features = [
        "day_of_week",
        "weather_code",
        "bts_line",
        "nearest_bts_station",
    ]
    preprocessing = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                numeric_features,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )
    return Pipeline(
        [
            ("preprocessing", preprocessing),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=160,
                    max_features=1.0,
                    min_samples_leaf=5,
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ]
    )


def write_analysis(data: pd.DataFrame, dropped_rows: int, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    vehicle_means = {column: (column, "mean") for column in VEHICLE_COLUMNS}

    hourly = (
        data.groupby(data["timestamp"].dt.hour)
        .agg(
            image_count=("total", "size"),
            mean_vehicles=("total", "mean"),
            median_vehicles=("total", "median"),
            **{f"mean_{column}": (column, "mean") for column in VEHICLE_COLUMNS},
        )
        .rename_axis("hour")
        .reset_index()
    )
    daily = (
        data.groupby("day_of_week")
        .agg(
            image_count=("total", "size"),
            mean_vehicles=("total", "mean"),
            median_vehicles=("total", "median"),
            **{f"mean_{column}": (column, "mean") for column in VEHICLE_COLUMNS},
        )
        .reset_index()
    )
    weather = (
        data.groupby("is_raining", dropna=False)
        .agg(
            image_count=("total", "size"),
            mean_vehicles=("total", "mean"),
            median_vehicles=("total", "median"),
            mean_precipitation=("precipitation", "mean"),
            **{f"mean_{column}": (column, "mean") for column in VEHICLE_COLUMNS},
        )
        .reset_index()
    )
    camera = data.groupby("camera_id").agg(
        image_count=("total", "size"),
        mean_vehicles=("total", "mean"),
        median_vehicles=("total", "median"),
        bts_line=("bts_line", "first"),
        bts_station=("nearest_bts_station", "first"),
        bts_station_name=("bts_station_name", "first"),
        **vehicle_means,
        **{column: (column, "first") for column in SPATIAL_COLUMNS},
    ).reset_index()
    bts_lines = (
        camera.groupby("bts_line")
        .agg(
            camera_count=("camera_id", "size"),
            mean_vehicles=("mean_vehicles", "mean"),
            **vehicle_means,
        )
        .reset_index()
    )
    bts_stations = (
        camera.groupby(["bts_station", "bts_station_name", "bts_line"])
        .agg(
            camera_count=("camera_id", "size"),
            image_count=("image_count", "sum"),
            mean_vehicles=("mean_vehicles", "mean"),
            median_camera_mean=("mean_vehicles", "median"),
            **vehicle_means,
            mean_distance_m=("nearest_bts_dist_m", "mean"),
            mean_bus_stops_within_300m=("bus_stops_within_300m", "mean"),
            mean_bus_routes_within_300m=("unique_bus_routes_300m", "mean"),
        )
        .reset_index()
        .sort_values(["camera_count", "mean_vehicles"], ascending=[False, False])
    )
    camera["bus_route_density_quartile"] = pd.NA
    valid_route_counts = camera["unique_bus_routes_300m"].dropna()
    if valid_route_counts.nunique() > 1:
        quartiles = pd.qcut(
            valid_route_counts,
            q=min(4, valid_route_counts.nunique()),
            labels=False,
            duplicates="drop",
        )
        camera.loc[quartiles.index, "bus_route_density_quartile"] = quartiles + 1
    bus_route_density = (
        camera.dropna(subset=["bus_route_density_quartile"])
        .groupby("bus_route_density_quartile")
        .agg(
            camera_count=("camera_id", "size"),
            min_unique_routes_300m=("unique_bus_routes_300m", "min"),
            max_unique_routes_300m=("unique_bus_routes_300m", "max"),
            mean_vehicles_per_camera=("mean_vehicles", "mean"),
            median_vehicles_per_camera=("mean_vehicles", "median"),
            **vehicle_means,
            mean_bus_stops_300m=("bus_stops_within_300m", "mean"),
        )
        .reset_index()
    )
    bus_route_camera_detail = camera[
        [
            "camera_id",
            "bts_station",
            "bts_station_name",
            "bts_line",
            "image_count",
            "mean_vehicles",
            "median_vehicles",
            *VEHICLE_COLUMNS,
            "bus_stops_within_300m",
            "unique_bus_routes_300m",
            "nearest_bts_dist_m",
            "bus_route_density_quartile",
        ]
    ].sort_values(
        ["unique_bus_routes_300m", "mean_vehicles"],
        ascending=[False, False],
        na_position="last",
    )
    spatial_correlations = pd.DataFrame(
        [
            {
                "vehicle_type": vehicle,
                "feature": column,
                "camera_count": int(camera[[vehicle, column]].dropna().shape[0]),
                "spearman_rho": camera[vehicle].corr(camera[column], method="spearman"),
            }
            for vehicle in VEHICLE_COLUMNS
            for column in SPATIAL_COLUMNS
        ]
    )

    rain_by_camera = data.groupby(["camera_id", "is_raining"])["total"].mean().unstack()
    rain_by_camera = rain_by_camera.dropna(subset=[0.0, 1.0], how="any") if {0.0, 1.0}.issubset(rain_by_camera.columns) else pd.DataFrame()
    within_camera_rain_difference = (
        float((rain_by_camera[1.0] - rain_by_camera[0.0]).mean())
        if not rain_by_camera.empty
        else np.nan
    )

    features = [
        "hour_sin",
        "hour_cos",
        "day_of_week",
        "weather_code",
        "bts_line",
        "nearest_bts_station",
        "precipitation",
        "is_raining",
        *SPATIAL_COLUMNS,
    ]
    X = data[features]
    y = data["total"]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_indices, test_indices = next(splitter.split(X, y, groups=data["camera_id"]))
    X_train, X_test = X.iloc[train_indices], X.iloc[test_indices]
    y_train, y_test = y.iloc[train_indices], y.iloc[test_indices]
    model = make_model()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "train_images": len(train_indices),
        "test_images": len(test_indices),
        "train_cameras": data.iloc[train_indices]["camera_id"].nunique(),
        "test_cameras": data.iloc[test_indices]["camera_id"].nunique(),
        "test_mean_baseline_mae": mean_absolute_error(y_test, np.full(len(y_test), y_train.mean())),
        "model_mae": mean_absolute_error(y_test, predictions),
        "model_rmse": mean_squared_error(y_test, predictions) ** 0.5,
        "model_r2": r2_score(y_test, predictions),
    }

    importance_sample = X_test.sample(n=min(4000, len(X_test)), random_state=42)
    importance_target = y_test.loc[importance_sample.index]
    importance = permutation_importance(
        model,
        importance_sample,
        importance_target,
        scoring="neg_mean_absolute_error",
        n_repeats=3,
        random_state=42,
        n_jobs=-1,
    )
    importance_table = pd.DataFrame(
        {
            "feature": features,
            "mae_increase_when_shuffled": importance.importances_mean,
            "std": importance.importances_std,
        }
    ).sort_values("mae_increase_when_shuffled", ascending=False)

    hourly.to_csv(output_dir / "traffic_by_hour.csv", index=False)
    daily.to_csv(output_dir / "traffic_by_day.csv", index=False)
    weather.to_csv(output_dir / "traffic_by_rain.csv", index=False)
    camera.sort_values("mean_vehicles", ascending=False).to_csv(
        output_dir / "traffic_by_camera.csv", index=False
    )
    spatial_correlations.to_csv(output_dir / "transit_correlations.csv", index=False)
    bts_lines.to_csv(output_dir / "traffic_by_bts_line.csv", index=False)
    bts_stations.to_csv(output_dir / "traffic_by_bts_station.csv", index=False)
    bus_route_camera_detail.to_csv(
        output_dir / "traffic_by_bus_route_density.csv", index=False
    )
    bus_route_density.to_csv(
        output_dir / "traffic_by_bus_route_density_quartiles.csv", index=False
    )
    importance_table.to_csv(output_dir / "feature_importance.csv", index=False)

    rain_values = weather.set_index("is_raining")
    rain_summary = "Rain comparison unavailable: no rain/no-rain camera pairs."
    if 0.0 in rain_values.index and 1.0 in rain_values.index:
        rain_summary = (
            f"Mean count was {rain_values.loc[1.0, 'mean_vehicles']:.2f} in rainy images "
            f"and {rain_values.loc[0.0, 'mean_vehicles']:.2f} in non-rainy images. "
            f"Among {len(rain_by_camera)} cameras observed in both conditions, the "
            f"camera-weighted mean rainy-minus-dry difference was "
            f"{within_camera_rain_difference:.2f} vehicles per image."
        )
    top_features = ", ".join(
        f"{row.feature} (+{row.mae_increase_when_shuffled:.3f} MAE)"
        for row in importance_table.head(5).itertuples()
    )
    top_cameras = camera.nlargest(5, "mean_vehicles")[
        ["camera_id", "mean_vehicles"]
    ].to_dict("records")
    low_cameras = camera.nsmallest(5, "mean_vehicles")[
        ["camera_id", "mean_vehicles"]
    ].to_dict("records")
    transit_lines = "\n".join(
        f"- `{row.feature}`: Spearman rho = {row.spearman_rho:.3f} "
        f"across {row.camera_count} cameras."
        for row in spatial_correlations.loc[
            spatial_correlations["vehicle_type"] == "total"
        ].itertuples()
    )
    route_correlations = spatial_correlations.loc[
        spatial_correlations["feature"] == "unique_bus_routes_300m"
    ]
    route_correlation_lines = "\n".join(
        f"- `{row.vehicle_type}`: rho = {row.spearman_rho:.3f} "
        f"across {row.camera_count} cameras."
        for row in route_correlations.itertuples()
    )
    route_density_lines = "\n".join(
        f"- Group {int(row.bus_route_density_quartile)} ({row.min_unique_routes_300m:.0f}-"
        f"{row.max_unique_routes_300m:.0f} nearby routes; {row.camera_count} cameras): "
        f"{row.mean_vehicles_per_camera:.2f} mean vehicles per camera."
        for row in bus_route_density.itertuples()
    )
    station_rank = bts_stations.sort_values("mean_vehicles", ascending=False)
    high_traffic_stations = "\n".join(
        f"- {row.bts_station_name} (`{row.bts_station}`, {row.camera_count} cameras): "
        f"{row.mean_vehicles:.2f} mean vehicles per camera."
        for row in station_rank.head(5).itertuples()
    )
    low_traffic_stations = "\n".join(
        f"- {row.bts_station_name} (`{row.bts_station}`, {row.camera_count} cameras): "
        f"{row.mean_vehicles:.2f} mean vehicles per camera."
        for row in station_rank.tail(5).sort_values("mean_vehicles").itertuples()
    )
    report = f"""# Traffic factor analysis

## Dataset

- Valid images: {len(data):,} across {data['camera_id'].nunique():,} cameras.
- Dropped rows with invalid timestamps, camera IDs, or non-negative vehicle counts: {dropped_rows:,}.
- Timestamp coverage: {data['timestamp'].min()} to {data['timestamp'].max()}.
- Target: YOLO `total` vehicles per image (not a calibrated traffic-density or flow measure).
- Grouped summaries include mean per-image counts for `car`, `pickup`, `motorcycle`,
  `bus`, `truck`, and `total`.

## Time and weather

{rain_summary}

Traffic by hour and weekday is in `traffic_by_hour.csv` and `traffic_by_day.csv`.
Rain-stratified counts are in `traffic_by_rain.csv`.
`traffic_by_bts_line.csv` summarizes average counts by the nearest BTS line.
`traffic_by_bts_station.csv` provides the station-level breakdown with station
names, camera counts, vehicle counts, and distance.

## Transit access across cameras

These are descriptive camera-level Spearman correlations between average vehicle
count and each numeric spatial transit feature. Nearest BTS line is summarized
separately; these are associations, not causal effects.

{transit_lines}

## BTS station-level comparison

The nearest-station lookup matched {len(bts_stations)} BTS stations. Values below
are average camera means; camera coverage varies by station, so treat rankings
as descriptive rather than as station effects.

Highest averages:

{high_traffic_stations}

Lowest averages:

{low_traffic_stations}

See `traffic_by_bts_station.csv` for every station, camera/image coverage,
distance, and nearby bus-stop/route averages.

## Bus-route density

Camera-level Spearman correlations between nearby unique bus routes and average
vehicle counts:

{route_correlation_lines}

`traffic_by_bus_route_density.csv` contains one row per camera. Its `car`,
`pickup`, `motorcycle`, `bus`, `truck`, and `total` columns are mean counts per
image for that camera. The quartile file includes the same vehicle breakdown.
Camera means by route-density quartile:

{route_density_lines}

The saved bus data contains only the number of unique routes within 300 m of each
camera, not route IDs or route names. This supports density-level analysis, but
not comparisons of individual bus routes. `traffic_by_bus_route_density.csv`
contains one row per camera; `traffic_by_bus_route_density_quartiles.csv`
contains the four-group summary.

## Predictive model

A random forest predicts `total` vehicle counts using time, weather, and transit features.
The evaluation holds out entire cameras (not random images), so test cameras are
unseen during training. The model excludes camera ID and location labels. Results
therefore measure generalization to held-out cameras, not a causal effect.

- Train/test images: {metrics['train_images']:,} / {metrics['test_images']:,}
- Train/test cameras: {metrics['train_cameras']:,} / {metrics['test_cameras']:,}
- Mean-only baseline MAE: {metrics['test_mean_baseline_mae']:.3f}
- Model MAE / RMSE / R²: {metrics['model_mae']:.3f} / {metrics['model_rmse']:.3f} / {metrics['model_r2']:.3f}
- Highest permutation importance: {top_features}

Permutation importance is the increase in held-out MAE after shuffling a feature;
it measures predictive usefulness, not direction or causation. See
`feature_importance.csv` and `transit_correlations.csv` for the full results.

## Highest / lowest camera averages

- Highest: {top_cameras}
- Lowest: {low_cameras}

Camera differences can reflect road layout, camera framing, and sampling as well
as traffic. The dataset covers about one week, so treat patterns as exploratory
and avoid interpreting them as long-term or causal effects.
"""
    (output_dir / "traffic_insights.md").write_text(report, encoding="utf-8")

    print(f"Analyzed {len(data):,} images from {data['camera_id'].nunique():,} cameras.")
    print(f"Saved report and CSV summaries to {output_dir}")
    print(
        f"Camera-held-out MAE: {metrics['model_mae']:.3f} "
        f"(mean-only baseline: {metrics['test_mean_baseline_mae']:.3f})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Integrated dataset CSV (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--bts-stations",
        type=Path,
        default=DEFAULT_BTS_STATIONS,
        help=f"BTS station-to-line CSV (default: {DEFAULT_BTS_STATIONS})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Directory for report and CSV results (default: {DEFAULT_OUTPUT})",
    )
    args = parser.parse_args()
    for path in (args.input, args.bts_stations):
        if not path.is_file():
            raise FileNotFoundError(f"Required input file not found: {path}")
    data, dropped_rows = load_data(args.input, args.bts_stations)
    write_analysis(data, dropped_rows, args.output_dir)


if __name__ == "__main__":
    main()
