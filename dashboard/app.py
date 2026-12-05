from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pydeck as pdk
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parent.parent
GOLD_DIRS = (ROOT_DIR / "data" / "gold", ROOT_DIR / "exports")
EVENTS_PATH = ROOT_DIR / "raw_data" / "vehicle_counts.csv"
CAMERA_INFO_PATH = ROOT_DIR / "raw_data" / "cctv_info.csv"
DISTRICT_BOUNDARY_PATH = ROOT_DIR / "data" / "gold" / "bangkok_districts.geojson"

ZONE_LABELS = {
    "phranakhon": "Phra Nakhon",
    "thon": "Thonburi",
}
ZONE_COLORS = {
    "Phra Nakhon": "#d62728",
    "Thonburi": "#1f77b4",
}
MAP_STYLES = {
    "Dark": pdk.map_styles.CARTO_DARK,
    "Light": pdk.map_styles.CARTO_LIGHT,
    "Road": pdk.map_styles.CARTO_ROAD,
}
VEHICLE_COLUMNS = {
    "cars": ("avg_cars", "Cars"),
    "motorcycles": ("avg_motorcycles", "Motorcycles"),
    "buses": ("avg_buses", "Buses"),
    "trucks": ("avg_trucks", "Trucks"),
}
RAW_VEHICLE_COLUMNS = ["car", "motorcycle", "bus", "truck"]
GOLD_STATIC_COLUMNS = [
    "camera_id",
    "zone_side",
    "district_en",
    "location_en",
    "latitude",
    "longitude",
    "land_price_thb_per_sqwah",
    "land_price_tier",
    "land_price_max_500m",
    "district_pop_total",
    "district_pop_density_per_km2",
]


st.set_page_config(
    page_title="Bangkok CCTV Traffic & Carbon",
    layout="wide",
)


def _read_table(name: str) -> pd.DataFrame:
    for directory in GOLD_DIRS:
        for suffix in (".parquet", ".csv"):
            path = directory / f"{name}{suffix}"
            if not path.exists():
                continue
            if suffix == ".parquet":
                return pd.read_parquet(path)
            return pd.read_csv(path, encoding="utf-8-sig", dtype={"camera_id": str})
    searched = ", ".join(str(directory / f"{name}.csv/.parquet") for directory in GOLD_DIRS)
    raise FileNotFoundError(f"Gold table '{name}' was not found. Checked: {searched}")


def _require_columns(frame: pd.DataFrame, required: list[str], table_name: str) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{table_name} is missing required columns: {', '.join(missing)}")


@st.cache_data(show_spinner=False)
def load_district_boundaries() -> dict:
    if not DISTRICT_BOUNDARY_PATH.exists():
        raise FileNotFoundError(f"District boundaries were not found: {DISTRICT_BOUNDARY_PATH}")
    with DISTRICT_BOUNDARY_PATH.open(encoding="utf-8") as source:
        boundaries = json.load(source)
    if boundaries.get("type") != "FeatureCollection" or not boundaries.get("features"):
        raise ValueError("Bangkok district boundaries must be a non-empty GeoJSON FeatureCollection")
    return boundaries


@st.cache_data(show_spinner=False)
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    camera = _read_table("gold_dashboard_summary")
    hourly = _read_table("gold_hourly_carbon_summary")
    if not EVENTS_PATH.exists():
        raise FileNotFoundError(f"Image-level vehicle data was not found: {EVENTS_PATH}")
    if not CAMERA_INFO_PATH.exists():
        raise FileNotFoundError(f"Camera metadata was not found: {CAMERA_INFO_PATH}")
    events = pd.read_csv(
        EVENTS_PATH,
        encoding="utf-8-sig",
        dtype={"camera_id": str, "district": str},
    )
    camera_info = pd.read_csv(
        CAMERA_INFO_PATH,
        encoding="utf-8-sig",
        dtype={"camera_id": str},
    )

    _require_columns(
        camera,
        [
            "camera_id",
            "zone_side",
            "district_th",
            "district_en",
            "latitude",
            "longitude",
            "frame_count",
            "avg_cars",
            "avg_motorcycles",
            "avg_buses",
            "avg_trucks",
            "avg_total_vehicles",
            "avg_co2_g_per_km",
            "land_price_thb_per_sqwah",
            "land_price_tier",
        ],
        "gold_dashboard_summary",
    )
    _require_columns(
        hourly,
        [
            "camera_id",
            "zone_side",
            "hour",
            "frame_count",
            "avg_co2_g_per_km",
        ],
        "gold_hourly_carbon_summary",
    )
    _require_columns(
        events,
        ["camera_id", "district", "hour", *RAW_VEHICLE_COLUMNS],
        "vehicle_counts.csv",
    )
    _require_columns(camera_info, ["camera_id", "location_en"], "cctv_info.csv")

    camera["camera_id"] = camera["camera_id"].astype(str).str.strip()
    camera["zone_side"] = camera["zone_side"].astype(str).str.strip().str.lower()
    camera_info["camera_id"] = camera_info["camera_id"].astype(str).str.strip()
    hourly["camera_id"] = hourly["camera_id"].astype(str).str.strip()
    hourly["zone_side"] = hourly["zone_side"].astype(str).str.strip().str.lower()
    events["camera_id"] = events["camera_id"].astype(str).str.strip()
    events["zone_side"] = events["district"].astype(str).str.strip().str.lower()
    camera_info = camera_info[["camera_id", "location_en"]].drop_duplicates("camera_id")
    camera = camera.merge(
        camera_info,
        on="camera_id",
        how="left",
        validate="one_to_one",
    )

    if camera["camera_id"].duplicated().any():
        raise ValueError("gold_dashboard_summary must contain one row per camera_id")
    if hourly.duplicated(["camera_id", "hour"]).any():
        raise ValueError("gold_hourly_carbon_summary contains duplicate camera_id/hour rows")

    camera_numeric = [
        "latitude",
        "longitude",
        "frame_count",
        "avg_cars",
        "avg_motorcycles",
        "avg_buses",
        "avg_trucks",
        "avg_total_vehicles",
        "avg_co2_g_per_km",
        "land_price_thb_per_sqwah",
    ]
    hourly_numeric = [
        "hour",
        "frame_count",
        "avg_co2_g_per_km",
    ]
    for column in camera_numeric:
        camera[column] = pd.to_numeric(camera[column], errors="coerce")
    for column in hourly_numeric:
        hourly[column] = pd.to_numeric(hourly[column], errors="coerce")
    for column in RAW_VEHICLE_COLUMNS + ["hour"]:
        events[column] = pd.to_numeric(events[column], errors="coerce")

    event_valid = (
        events["camera_id"].ne("")
        & events["hour"].notna()
        & events[RAW_VEHICLE_COLUMNS].notna().all(axis=1)
    )
    dropped_event_rows = int((~event_valid).sum())
    events = events.loc[event_valid].copy()
    events["hour"] = events["hour"].astype(int)
    events["vehicle_total"] = events[RAW_VEHICLE_COLUMNS].sum(axis=1)

    if camera[camera_numeric].isna().any().any():
        raise ValueError("Gold summary has missing or non-numeric values in required metrics")
    if hourly[hourly_numeric].isna().any().any():
        raise ValueError("Gold hourly summary has missing or non-numeric values in required metrics")

    unrepresented = set(camera["camera_id"]) - set(events["camera_id"])
    if unrepresented:
        raise ValueError(
            "Image-level data is missing for Gold cameras: " + ", ".join(sorted(unrepresented))
        )

    source_total_mismatch = 0
    if "total_vehicles" in events.columns:
        source_total = pd.to_numeric(events["total_vehicles"], errors="coerce")
        source_total_mismatch = int(
            (source_total.notna() & source_total.ne(events["vehicle_total"])).sum()
        )

    quality = {
        "dropped_event_rows": dropped_event_rows,
        "source_total_mismatch": source_total_mismatch,
    }
    return camera, hourly, events, quality


def build_camera_metrics(
    camera: pd.DataFrame,
    hourly: pd.DataFrame,
    events: pd.DataFrame,
    selected_hours: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected_events = events.loc[events["hour"].isin(selected_hours)].copy()
    selected_hourly = hourly.loc[hourly["hour"].isin(selected_hours)].copy()

    if selected_events.empty:
        return pd.DataFrame(), selected_events

    raw_metrics = (
        selected_events.groupby("camera_id", as_index=False)
        .agg(
            frame_count=("camera_id", "size"),
            total_cars=("car", "sum"),
            total_motorcycles=("motorcycle", "sum"),
            total_buses=("bus", "sum"),
            total_trucks=("truck", "sum"),
            total_vehicles=("vehicle_total", "sum"),
            avg_cars=("car", "mean"),
            avg_motorcycles=("motorcycle", "mean"),
            avg_buses=("bus", "mean"),
            avg_trucks=("truck", "mean"),
            avg_total_vehicles=("vehicle_total", "mean"),
        )
    )

    selected_hourly["carbon_proxy_sum"] = (
        selected_hourly["avg_co2_g_per_km"] * selected_hourly["frame_count"]
    )
    carbon_metrics = (
        selected_hourly.groupby("camera_id", as_index=False)
        .agg(
            carbon_proxy_sum=("carbon_proxy_sum", "sum"),
            carbon_frame_count=("frame_count", "sum"),
        )
    )
    carbon_metrics["avg_co2_g_per_km"] = (
        carbon_metrics["carbon_proxy_sum"]
        / carbon_metrics["carbon_frame_count"].replace(0, np.nan)
    )
    if set(selected_hours) == set(hourly["hour"].astype(int).unique()):
        carbon_metrics = raw_metrics[["camera_id", "frame_count"]].merge(
            camera[["camera_id", "avg_co2_g_per_km"]],
            on="camera_id",
            how="left",
            validate="one_to_one",
        )
        carbon_metrics = carbon_metrics.rename(
            columns={"frame_count": "carbon_frame_count"}
        )
        carbon_metrics["carbon_proxy_sum"] = (
            carbon_metrics["avg_co2_g_per_km"] * carbon_metrics["carbon_frame_count"]
        )

    static_columns = [column for column in GOLD_STATIC_COLUMNS if column in camera.columns]
    metrics = (
        camera[static_columns]
        .merge(raw_metrics, on="camera_id", how="inner", validate="one_to_one")
        .merge(carbon_metrics, on="camera_id", how="left", validate="one_to_one")
    )
    metrics["zone_label"] = metrics["zone_side"].map(ZONE_LABELS).fillna(
        metrics["zone_side"].str.title()
    )
    metrics["location"] = metrics["location_en"].fillna("") if "location_en" in metrics else ""
    metrics["district_en"] = metrics["district_en"].fillna("Unknown")
    return metrics, selected_events


def filter_data(
    frame: pd.DataFrame,
    zones: list[str],
) -> pd.DataFrame:
    return frame.loc[frame["zone_label"].isin(zones)].copy()


def summarize_groups(frame: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    grouped = frame.groupby(group_columns, dropna=False)
    result = grouped.agg(
        camera_count=("camera_id", "nunique"),
        frame_count=("frame_count", "sum"),
        total_vehicles=("total_vehicles", "sum"),
        total_cars=("total_cars", "sum"),
        total_motorcycles=("total_motorcycles", "sum"),
        total_buses=("total_buses", "sum"),
        total_trucks=("total_trucks", "sum"),
        avg_vehicles_per_camera=("avg_total_vehicles", "mean"),
        avg_land_price=("land_price_thb_per_sqwah", "mean"),
        avg_co2_per_camera=("avg_co2_g_per_km", "mean"),
        carbon_proxy_sum=("carbon_proxy_sum", "sum"),
        carbon_frame_count=("carbon_frame_count", "sum"),
    ).reset_index()
    result["avg_vehicles_per_image"] = (
        result["total_vehicles"] / result["frame_count"].replace(0, np.nan)
    )
    result["avg_co2_per_image"] = (
        result["carbon_proxy_sum"]
        / result["carbon_frame_count"].replace(0, np.nan)
    )
    return result


def _rgb_gradient(
    values: pd.Series,
    low: tuple[int, int, int],
    high: tuple[int, int, int],
    alpha: int = 150,
    value_range: tuple[float, float] | None = None,
) -> list[list[int]]:
    numeric = pd.to_numeric(values, errors="coerce")
    minimum, maximum = value_range or (numeric.min(), numeric.max())
    if pd.isna(minimum) or pd.isna(maximum) or minimum == maximum:
        ratios = np.full(len(numeric), 0.5)
    else:
        ratios = ((numeric - minimum) / (maximum - minimum)).fillna(0.5).to_numpy()
    return [
        [
            int(low[index] + ratio * (high[index] - low[index]))
            for index in range(3)
        ]
        + [alpha]
        for ratio in ratios
    ]


def _district_key(value: object) -> str:
    key = "".join(character for character in str(value).casefold() if character.isalnum())
    return "pathumwan" if key == "parthumwan" else key


def _format_metric(value: object, decimals: int = 2) -> str:
    if pd.isna(value):
        return "Not available"
    return f"{value:,.{decimals}f}"


def _district_geojson(
    boundaries: dict,
    camera_data: pd.DataFrame,
    district_shading: str,
    value_range: tuple[float, float] | None = None,
) -> dict:
    selected = camera_data.copy()
    selected["district_key"] = selected["district_en"].map(_district_key)
    summary = (
        selected.groupby("district_key", as_index=False)
        .agg(
            district_en=("district_en", "first"),
            district_avg_land_price=("land_price_thb_per_sqwah", "mean"),
            district_avg_co2_proxy=("avg_co2_g_per_km", "mean"),
            camera_count=("camera_id", "nunique"),
            zone_label=(
                "zone_label",
                lambda values: " / ".join(sorted(values.dropna().astype(str).unique())),
            ),
        )
    )
    if district_shading == "Land price":
        metric_column = "district_avg_land_price"
        low_color, high_color = (232, 242, 235), (77, 132, 99)
    else:
        metric_column = "district_avg_co2_proxy"
        low_color, high_color = (255, 237, 160), (189, 0, 38)
    colors = _rgb_gradient(
        summary[metric_column],
        low_color,
        high_color,
        alpha=175,
        value_range=value_range,
    )
    summaries = {
        row.district_key: {
            "district_avg_land_price": row.district_avg_land_price,
            "district_avg_co2_proxy": row.district_avg_co2_proxy,
            "camera_count": int(row.camera_count),
            "zone_label": row.zone_label,
            "fill_color": color,
        }
        for row, color in zip(summary.itertuples(index=False), colors)
    }

    features = []
    for feature in boundaries["features"]:
        properties = dict(feature.get("properties", {}))
        properties["district_en"] = properties.get("district_en", "")
        district = summaries.get(_district_key(properties["district_en"]))
        properties.update(
            {
                "feature_type": "District",
                "zone_label": (
                    district["zone_label"] if district else "No selected cameras"
                ),
                "camera_count": district["camera_count"] if district else 0,
                "district_avg_land_price": (
                    _format_metric(district["district_avg_land_price"], 0)
                    if district
                    else "Not available"
                ),
                "district_avg_co2_proxy": (
                    _format_metric(district["district_avg_co2_proxy"])
                    if district
                    else "Not available"
                ),
                "fill_color": district["fill_color"] if district else [255, 255, 255, 0],
                "tooltip_details": (
                    "Hover a camera dot for individual camera metrics."
                    if district
                    else "No selected cameras in this district."
                ),
            }
        )
        features.append(
            {
                "type": "Feature",
                "geometry": feature.get("geometry"),
                "properties": properties,
            }
        )
    return {"type": "FeatureCollection", "features": features}


def render_map(
    camera_data: pd.DataFrame,
    show_camera: bool,
    show_districts: bool,
    show_carbon: bool,
    carbon_overlay: str,
    district_shading: str,
    map_style: str,
    value_range: tuple[float, float] | None = None,
    chart_key: str = "camera_map",
    chart_height: int = 590,
) -> None:
    plot_data = camera_data.dropna(subset=["latitude", "longitude"]).copy()
    if plot_data.empty:
        st.info("No camera coordinates are available for this selection.")
        return

    plot_data["district_key"] = plot_data["district_en"].map(_district_key)
    district_summary = (
        plot_data.groupby("district_key", as_index=False)
        .agg(
            district_avg_land_price=("land_price_thb_per_sqwah", "mean"),
            district_avg_co2_proxy=("avg_co2_g_per_km", "mean"),
            camera_count=("camera_id", "nunique"),
        )
    )
    district_counts = district_summary.set_index("district_key")["camera_count"]
    district_prices = district_summary.set_index("district_key")[
        "district_avg_land_price"
    ]
    district_co2 = district_summary.set_index("district_key")["district_avg_co2_proxy"]
    plot_data["camera_count"] = (
        plot_data["district_key"].map(district_counts).fillna(0).astype(int)
    )
    plot_data["district_avg_land_price"] = plot_data["district_key"].map(district_prices)
    plot_data["district_avg_co2_proxy"] = plot_data["district_key"].map(district_co2)
    plot_data["camera_color"] = [[55, 65, 81, 240]] * len(plot_data)
    plot_data["camera_radius"] = 45
    plot_data["feature_type"] = "Camera"
    plot_data["tooltip_details"] = plot_data.apply(
        lambda row: (
            f"Camera ID: {row['camera_id']} | "
            f"Location: {row['location_en']} | "
            f"Vehicles/image: {_format_metric(row['avg_total_vehicles'])} | "
            f"CO2 proxy: {_format_metric(row['avg_co2_g_per_km'])} g/km | "
            f"Camera land price: THB "
            f"{_format_metric(row['land_price_thb_per_sqwah'], 0)}/sq.wah"
        ),
        axis=1,
    )

    layers = []
    if show_districts:
        layers.append(
            pdk.Layer(
                "GeoJsonLayer",
                data=_district_geojson(
                    load_district_boundaries(),
                    plot_data,
                    district_shading,
                    value_range,
                ),
                get_fill_color="properties.fill_color",
                get_line_color=[95, 105, 110, 190],
                get_line_width=1.5,
                line_width_min_pixels=1.5,
                filled=True,
                stroked=True,
                auto_highlight=False,
                pickable=True,
            )
        )

    if show_carbon:
        carbon_data = plot_data.dropna(subset=["avg_co2_g_per_km"]).copy()
        if not carbon_data.empty:
            carbon_values = carbon_data["avg_co2_g_per_km"]
            max_carbon = carbon_values.max()
            carbon_data["heat_weight"] = (
                carbon_values / max_carbon if max_carbon > 0 else 0
            )
            if carbon_overlay == "Heatmap":
                layers.append(
                    pdk.Layer(
                        "HeatmapLayer",
                        data=carbon_data,
                        get_position="[longitude, latitude]",
                        get_weight="heat_weight",
                        radius_pixels=26,
                        intensity=1.1,
                        threshold=0.05,
                        aggregation="MEAN",
                        color_range=[
                            [255, 255, 178, 45],
                            [254, 217, 118, 125],
                            [254, 178, 76, 185],
                            [253, 141, 60, 215],
                            [240, 59, 32, 235],
                            [189, 0, 38, 250],
                        ],
                    )
                )
            else:
                carbon_spread = max_carbon - carbon_values.min()
                carbon_data["carbon_radius"] = (
                    8 + (carbon_values - carbon_values.min()) / carbon_spread * 12
                    if carbon_spread
                    else 14
                )
                carbon_data["carbon_color"] = _rgb_gradient(
                    carbon_values,
                    (254, 217, 118),
                    (189, 0, 38),
                    alpha=180,
                )
                layers.append(
                    pdk.Layer(
                        "ScatterplotLayer",
                        data=carbon_data,
                        get_position="[longitude, latitude]",
                        get_fill_color="carbon_color",
                        get_radius="carbon_radius",
                        radius_units="pixels",
                        radius_min_pixels=8,
                        radius_max_pixels=20,
                        opacity=0.65,
                        pickable=False,
                    )
                )

    if show_camera:
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=plot_data,
                get_position="[longitude, latitude]",
                get_fill_color="camera_color",
                get_line_color=[255, 255, 255, 190],
                get_radius="camera_radius",
                radius_min_pixels=4,
                radius_max_pixels=9,
                stroked=True,
                auto_highlight=True,
                highlight_color=[55, 65, 81, 220],
                pickable=True,
            )
        )

    if not layers:
        st.info("Enable at least one map layer above the map.")
        return

    tooltip = {
        "html": (
            "<b>{feature_type}</b><br/>"
            "Side: {zone_label}<br/>"
            "District: {district_en}<br/>"
            "Cameras in district: {camera_count}<br/>"
            "District CO2 proxy (avg/camera): {district_avg_co2_proxy} g/km<br/>"
            "District average land price: THB {district_avg_land_price}/sq.wah<br/>"
            "{tooltip_details}"
        ),
        "style": {"backgroundColor": "#18212f", "color": "white"},
    }
    deck = pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(
            latitude=float(plot_data["latitude"].mean()),
            longitude=float(plot_data["longitude"].mean()),
            zoom=10.5,
            pitch=0,
        ),
        map_style=MAP_STYLES[map_style],
        tooltip=tooltip,
    )
    st.pydeck_chart(
        deck,
        use_container_width=True,
        height=chart_height,
        key=chart_key,
    )


def render_map_legend(
    show_districts: bool,
    show_carbon: bool,
    show_camera: bool,
    district_shading: str,
    carbon_overlay: str,
) -> None:
    items = []
    if show_districts:
        if district_shading == "Land price":
            items.append(
                "District fill: pale-to-dark green shows lower-to-higher average land price."
            )
        else:
            items.append(
                "District fill: pale yellow-to-dark red shows lower-to-higher average CO2 proxy per camera."
            )
        items.append(
            "District boundaries: thin lines show all 50 districts, including those without selected cameras."
        )
    if show_carbon:
        if carbon_overlay == "Heatmap":
            items.append(
                "CO2 layer: yellow-to-red intensity shows CO2 proxy density around sampled cameras."
            )
        else:
            items.append(
                "CO2 layer: circle size and yellow-to-red color show per-image CO2 proxy at camera locations."
            )
    if show_camera:
        items.append("Camera dots: dark gray points show selected camera locations.")

    if items:
        st.markdown("**Legend**\n\n" + "\n".join(f"- {item}" for item in items))
    if show_carbon and carbon_overlay == "Heatmap":
        st.caption(
            "The heatmap reflects CO2 proxy density around selected cameras from the "
            "22-camera sample. Nearby cameras naturally overlap; this is not "
            "city-wide interpolation."
        )
    elif show_carbon:
        st.caption(
            "Proportional circles show per-image CO2 proxy around selected cameras "
            "from the 22-camera sample, not city-wide interpolation."
        )


def render_zone_kpis(camera_data: pd.DataFrame) -> pd.DataFrame:
    zone_summary = summarize_groups(camera_data, ["zone_label"])
    if zone_summary.empty:
        st.info("No data matches the selected filters.")
        return zone_summary

    comparison = zone_summary.set_index("zone_label")
    columns = st.columns(max(1, len(zone_summary)))
    for column, (_, row) in zip(columns, zone_summary.iterrows()):
        with column:
            with st.container(border=True):
                st.subheader(row["zone_label"])
                other_zones = comparison.drop(index=row["zone_label"], errors="ignore")
                other = other_zones.iloc[0] if not other_zones.empty else None

                def delta(metric: str) -> str | None:
                    if other is None or pd.isna(other[metric]) or other[metric] == 0:
                        return None
                    change = (row[metric] / other[metric] - 1) * 100
                    return f"{change:+.1f}% vs other side"

                metric_columns = st.columns(2)
                metric_columns[0].metric(
                    "Average land price (THB/sq.wah)",
                    f"{row['avg_land_price']:,.0f}",
                    delta=delta("avg_land_price"),
                    delta_color="off",
                )
                metric_columns[1].metric(
                    "CO2 proxy/image (g/km)",
                    f"{row['avg_co2_per_image']:,.2f}",
                    delta=delta("avg_co2_per_image"),
                    delta_color="off",
                )

                metric_columns = st.columns(2)
                metric_columns[0].metric(
                    "Vehicles/image",
                    f"{row['avg_vehicles_per_image']:,.2f}",
                    delta=delta("avg_vehicles_per_image"),
                    delta_color="off",
                )
                metric_columns[1].metric(
                    "Vehicles/camera (avg)",
                    f"{row['avg_vehicles_per_camera']:,.2f}",
                    delta=delta("avg_vehicles_per_camera"),
                    delta_color="off",
                )

                metric_columns = st.columns(2)
                metric_columns[0].metric(
                    "CO2 proxy/camera (g/km)",
                    f"{row['avg_co2_per_camera']:,.2f}",
                    delta=delta("avg_co2_per_camera"),
                    delta_color="off",
                )
                metric_columns[1].metric(
                    "Vehicle detections (total)",
                    f"{int(row['total_vehicles']):,}",
                )
                metric_columns = st.columns(2)
                metric_columns[0].metric(
                    "Accumulated proxy index (M)",
                    f"{row['carbon_proxy_sum'] / 1_000_000:,.2f}",
                )
                metric_columns[1].metric("Cameras", f"{int(row['camera_count']):,}")
    return zone_summary


def render_vehicle_summary(camera_data: pd.DataFrame) -> None:
    st.subheader("Vehicle counts and composition")
    view = st.radio(
        "View",
        ["Average per camera", "Vehicle-type share"],
        horizontal=True,
        key="vehicle_view",
    )
    zone_values = (
        camera_data.groupby("zone_label")[[column for column, _ in VEHICLE_COLUMNS.values()]]
        .mean()
        .reset_index()
    )
    metric_labels = {column: label for column, label in VEHICLE_COLUMNS.values()}

    if view == "Vehicle-type share":
        vehicle_types = list(metric_labels.values())
        colors = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759"]
        zones = zone_values.to_dict("records")
        fig = make_subplots(
            rows=1,
            cols=len(zones),
            specs=[[{"type": "domain"} for _ in zones]],
            subplot_titles=zone_values["zone_label"].tolist(),
            horizontal_spacing=0.12,
        )
        for index, row in enumerate(zones, start=1):
            values = [
                0 if pd.isna(row[column]) else row[column]
                for column, _ in VEHICLE_COLUMNS.values()
            ]
            total = sum(values)
            labels = [
                f"{value / total:.1%}" if total and value / total >= 0.05 else ""
                for value in values
            ]
            fig.add_trace(
                go.Pie(
                    labels=vehicle_types,
                    values=values,
                    name=row["zone_label"],
                    marker_colors=colors,
                    text=labels,
                    textinfo="text",
                    textposition="inside",
                    insidetextorientation="horizontal",
                    sort=False,
                    showlegend=index == 1,
                    hovertemplate=(
                        "<b>%{label}</b><br>"
                        "Average per camera: %{value:,.2f}<br>"
                        "Share: %{percent}<extra>%{fullData.name}</extra>"
                    ),
                ),
                row=1,
                col=index,
            )
        fig.update_layout(
            title="Vehicle-type share by side",
            legend_title="Vehicle type",
            margin=dict(l=10, r=10, t=70, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)
        return

    long = zone_values.melt(
        id_vars="zone_label",
        var_name="vehicle_metric",
        value_name="value",
    )
    long["Vehicle type"] = long["vehicle_metric"].map(metric_labels)

    y_title = "Average vehicles per camera/image"
    long["bar_label"] = np.where(
        long["value"] >= 0.5,
        long["value"].map(lambda value: f"{value:.1f}"),
        "",
    )

    fig = px.bar(
        long,
        x="zone_label",
        y="value",
        color="Vehicle type",
        barmode="stack",
        text="bar_label",
        hover_data={"value": ":,.2f"},
        color_discrete_sequence=["#4e79a7", "#f28e2b", "#59a14f", "#e15759"],
        labels={"zone_label": "Side", "value": y_title},
        title="Vehicle detections from camera images",
    )
    fig.update_traces(
        width=0.42,
        textposition="inside",
        insidetextanchor="middle",
    )
    fig.update_layout(
        yaxis_title=y_title,
        xaxis_title="",
        legend_title="",
        bargap=0.38,
        margin=dict(l=10, r=10, t=55, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_land_tier_comparison(camera_data: pd.DataFrame) -> None:
    st.subheader("Traffic and CO2 proxy by land-price tier")
    valid = camera_data.dropna(subset=["land_price_tier"]).copy()
    if valid.empty:
        st.info("No land-price tiers are available for this selection.")
        return

    tier_order = [
        "Low (<45k)",
        "Medium (45k-80k)",
        "High (80k-150k)",
        "Prime CBD (>=150k)",
    ]
    valid["land_price_tier"] = pd.Categorical(
        valid["land_price_tier"],
        categories=tier_order,
        ordered=True,
    )
    tier_summary = (
        valid.groupby(["land_price_tier", "zone_label"], observed=True, as_index=False)
        .agg(
            cameras=("camera_id", "nunique"),
            avg_vehicles_per_camera=("avg_total_vehicles", "mean"),
            avg_co2_per_camera=("avg_co2_g_per_km", "mean"),
        )
    )
    tier_summary["camera_label"] = tier_summary["cameras"].map(
        lambda count: f"n={int(count)}"
    )
    vehicle_chart, carbon_chart = st.columns(2)
    with vehicle_chart:
        fig_vehicles = px.bar(
            tier_summary,
            x="land_price_tier",
            y="avg_vehicles_per_camera",
            color="zone_label",
            barmode="group",
            color_discrete_map=ZONE_COLORS,
            hover_data={"cameras": True},
            text="camera_label",
            labels={
                "land_price_tier": "Land-price tier",
                "avg_vehicles_per_camera": "Average vehicles/camera (per image)",
                "zone_label": "Side",
            },
            title="Average vehicles per camera",
        )
        fig_vehicles.update_traces(textposition="outside", cliponaxis=False, width=0.36)
        fig_vehicles.update_layout(margin=dict(t=55, b=45))
        st.plotly_chart(fig_vehicles, use_container_width=True)
    with carbon_chart:
        fig_carbon = px.bar(
            tier_summary,
            x="land_price_tier",
            y="avg_co2_per_camera",
            color="zone_label",
            barmode="group",
            color_discrete_map=ZONE_COLORS,
            hover_data={"cameras": True},
            text="camera_label",
            labels={
                "land_price_tier": "Land-price tier",
                "avg_co2_per_camera": "CO2 proxy (g/km)",
                "zone_label": "Side",
            },
            title="Average CO2 proxy per camera",
        )
        fig_carbon.update_traces(textposition="outside", cliponaxis=False, width=0.36)
        fig_carbon.update_layout(showlegend=False, margin=dict(t=55, b=45))
        st.plotly_chart(fig_carbon, use_container_width=True)
    st.caption("Bar labels show the number of cameras in each side/tier group.")


def render_relationships(camera_data: pd.DataFrame) -> None:
    st.subheader("Land price and CO2 proxy")
    valid = camera_data.dropna(
        subset=["land_price_thb_per_sqwah", "avg_co2_g_per_km"]
    ).copy()
    if valid.empty:
        st.info("Land-price or CO2 proxy values are unavailable for this selection.")
        return

    fig = px.scatter(
        valid,
        x="land_price_thb_per_sqwah",
        y="avg_co2_g_per_km",
        size="avg_total_vehicles",
        color="zone_label",
        color_discrete_map=ZONE_COLORS,
        hover_name="camera_id",
        hover_data={
            "location": True,
            "district_en": True,
            "avg_total_vehicles": ":.2f",
            "avg_co2_g_per_km": ":.2f",
            "land_price_thb_per_sqwah": ":,.0f",
            "zone_label": True,
        },
        size_max=28,
        labels={
            "land_price_thb_per_sqwah": "Land price (THB/sq.wah)",
            "avg_co2_g_per_km": "Average CO2 proxy/image (g/km)",
            "avg_total_vehicles": "Average vehicles/image",
            "zone_label": "Side",
        },
        title="One point per camera: land price, CO2 proxy, and traffic",
    )
    x = valid["land_price_thb_per_sqwah"].to_numpy(dtype=float)
    y = valid["avg_co2_g_per_km"].to_numpy(dtype=float)
    correlation = np.nan
    if len(valid) >= 2 and np.ptp(x) > 0 and np.ptp(y) > 0:
        correlation = float(np.corrcoef(x, y)[0, 1])
    if len(valid) >= 3 and np.ptp(x) > 0:
        slope, intercept = np.polyfit(x, y, 1)
        line_x = np.linspace(x.min(), x.max(), 100)
        fig.add_trace(
            go.Scatter(
                x=line_x,
                y=slope * line_x + intercept,
                mode="lines",
                name="OLS trend",
                line=dict(color="#343a40", dash="dash"),
            )
        )
    fig.update_layout(margin=dict(l=10, r=10, t=55, b=10))
    st.plotly_chart(fig, use_container_width=True)

    metric_columns = st.columns(3)
    metric_columns[0].metric("Cameras in plot (n)", f"{len(valid):,}")
    metric_columns[1].metric(
        "Pearson r",
        f"{correlation:.3f}" if np.isfinite(correlation) else "Unavailable",
    )
    metric_columns[2].metric(
        "Cameras by side",
        " · ".join(
            f"{name} {count}"
            for name, count in valid["zone_label"].value_counts().items()
        ),
    )
    st.caption("Correlation is exploratory for the selected camera sample; it does not imply causation.")

    st.subheader("Distributions by side")
    carbon_plot, price_plot = st.columns(2)
    with carbon_plot:
        fig_carbon = px.box(
            valid,
            x="zone_label",
            y="avg_co2_g_per_km",
            color="zone_label",
            color_discrete_map=ZONE_COLORS,
            points="all",
            custom_data=["camera_id", "district_en"],
            labels={
                "zone_label": "Side",
                "avg_co2_g_per_km": "Average CO2 proxy/image (g/km)",
            },
            title="CO2 proxy per camera",
        )
        fig_carbon.update_traces(
            hoveron="points",
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>District: %{customdata[1]}<br>"
                "CO2 proxy: %{y:,.2f} g/km<extra></extra>"
            ),
            marker_size=7,
        )
        fig_carbon.update_layout(showlegend=False)
        st.plotly_chart(fig_carbon, use_container_width=True)
    with price_plot:
        fig_price = px.box(
            valid,
            x="zone_label",
            y="land_price_thb_per_sqwah",
            color="zone_label",
            color_discrete_map=ZONE_COLORS,
            points="all",
            custom_data=["camera_id", "district_en"],
            labels={
                "zone_label": "Side",
                "land_price_thb_per_sqwah": "Land price (THB/sq.wah)",
            },
            title="Land price per camera",
        )
        fig_price.update_traces(
            hoveron="points",
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>District: %{customdata[1]}<br>"
                "Land price: THB %{y:,.0f}/sq.wah<extra></extra>"
            ),
            marker_size=7,
        )
        fig_price.update_layout(showlegend=False)
        st.plotly_chart(fig_price, use_container_width=True)


def _detail_table(camera_data: pd.DataFrame, level: str) -> pd.DataFrame:
    if level == "Camera":
        columns = [
            "camera_id",
            "zone_label",
            "district_en",
            "location",
            "frame_count",
            "avg_total_vehicles",
            "total_vehicles",
            "avg_co2_g_per_km",
            "land_price_thb_per_sqwah",
            "land_price_tier",
        ]
        return camera_data[[column for column in columns if column in camera_data.columns]].copy()
    if level == "District":
        return summarize_groups(camera_data, ["zone_label", "district_en"])
    return summarize_groups(camera_data, ["zone_label"])


def render_detail_table(camera_data: pd.DataFrame) -> None:
    st.subheader("Camera and area data")
    selector, download = st.columns([0.72, 0.28], vertical_alignment="bottom")
    with selector:
        level = st.radio(
            "Summary level",
            ["Camera", "District", "Side"],
            horizontal=True,
            label_visibility="collapsed",
        )
    table = _detail_table(camera_data, level)
    number_formats = {
        "frame_count": st.column_config.NumberColumn("Images", format="%,d"),
        "camera_count": st.column_config.NumberColumn("Cameras", format="%,d"),
        "total_vehicles": st.column_config.NumberColumn("Vehicle detections", format="%,d"),
        "avg_total_vehicles": st.column_config.NumberColumn("Vehicles/image", format="%,.2f"),
        "avg_vehicles_per_camera": st.column_config.NumberColumn("Vehicles/camera", format="%,.2f"),
        "avg_land_price": st.column_config.NumberColumn("Average land price (THB/sq.wah)", format="THB %,.0f"),
        "land_price_thb_per_sqwah": st.column_config.NumberColumn("Land price (THB/sq.wah)", format="THB %,.0f"),
        "avg_co2_g_per_km": st.column_config.NumberColumn("CO2 proxy (g/km)", format="%,.2f"),
        "avg_co2_per_image": st.column_config.NumberColumn("CO2 proxy/image (g/km)", format="%,.2f"),
        "avg_co2_per_camera": st.column_config.NumberColumn("CO2 proxy/camera (g/km)", format="%,.2f"),
    }
    with download:
        st.download_button(
            "Download filtered table as CSV",
            data=table.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
            file_name=f"bangkok_cctv_{level.lower()}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    st.dataframe(
        table,
        column_config={key: value for key, value in number_formats.items() if key in table.columns},
        hide_index=True,
        use_container_width=True,
    )


def main() -> None:
    st.title("Bangkok CCTV Traffic, CO2 Proxy, and Land Prices")

    try:
        camera, hourly, events, quality = load_data()
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
        st.error(f"Dashboard data could not be loaded: {error}")
        st.stop()

    if quality["dropped_event_rows"]:
        st.warning(
            f"Skipped {quality['dropped_event_rows']:,} image rows with invalid "
            "camera, hour, or vehicle counts."
        )
    if quality["source_total_mismatch"]:
        st.warning(
            f"{quality['source_total_mismatch']:,} images have vehicle totals that "
            "do not match the class counts. Totals use class counts."
        )

    available_zones = set(camera["zone_side"].map(ZONE_LABELS).fillna(camera["zone_side"]))
    all_zones = [
        ZONE_LABELS[zone]
        for zone in ("phranakhon", "thon")
        if ZONE_LABELS[zone] in available_zones
    ]
    selected_zones = all_zones
    with st.sidebar:
        st.header("Filters")
        st.markdown("**Map comparison**")
        overlay_sides = st.checkbox(
            "Overlay sides on one map",
            value=True,
            key="overlay_sides",
            help="Turn off to show Phra Nakhon and Thonburi on separate maps.",
        )
        available_hours = sorted(hourly["hour"].astype(int).unique().tolist())
        time_columns = st.columns(2)
        with time_columns[0]:
            start_hour = st.selectbox(
                "Start time",
                available_hours,
                index=0,
                format_func=lambda hour: f"{hour:02d}:00",
                key="start_hour",
            )
        end_options = [hour for hour in available_hours if hour >= start_hour]
        if st.session_state.get("end_hour") not in end_options:
            st.session_state["end_hour"] = end_options[-1]
        with time_columns[1]:
            end_hour = st.selectbox(
                "End time",
                end_options,
                format_func=lambda hour: f"{hour:02d}:00",
                key="end_hour",
            )
        selected_hours = [
            hour for hour in available_hours if start_hour <= hour <= end_hour
        ]
        st.divider()
        st.subheader("Map appearance")
        map_style = st.selectbox(
            "Select Base Map Style",
            list(MAP_STYLES),
            index=1,
            key="map_style",
        )

        st.divider()
        st.subheader("Map layers")
        st.markdown("**District layer**")
        show_districts = st.checkbox("Boundaries and shading", value=True)
        district_shading = st.radio(
            "District fill",
            ["CO2 proxy intensity", "Land price"],
            horizontal=True,
        )
        st.markdown("**CO2 layer**")
        show_carbon = st.checkbox("CO2 proxy overlay", value=True)
        carbon_overlay = st.radio(
            "CO2 display",
            ["Heatmap", "Proportional circles"],
            horizontal=True,
            key="carbon_overlay",
        )
        st.markdown("**Camera layer**")
        show_camera = st.checkbox("Camera dots", value=True)

    camera_metrics, _ = build_camera_metrics(
        camera,
        hourly,
        events,
        selected_hours,
    )
    if camera_metrics.empty:
        st.warning("No images are available in the selected time range.")
        st.stop()

    filtered_cameras = filter_data(
        camera_metrics,
        selected_zones,
    )
    if filtered_cameras.empty:
        st.warning("No data matches the selected filters.")
        st.stop()

    map_data = filtered_cameras.dropna(subset=["latitude", "longitude"])
    district_metric = (
        "land_price_thb_per_sqwah"
        if district_shading == "Land price"
        else "avg_co2_g_per_km"
    )
    district_values = (
        map_data.groupby(map_data["district_en"].map(_district_key))[district_metric]
        .mean()
        .pipe(pd.to_numeric, errors="coerce")
        .dropna()
    )
    map_value_range = (
        (float(district_values.min()), float(district_values.max()))
        if not district_values.empty
        else None
    )

    st.caption(
        f"{filtered_cameras['camera_id'].nunique()} cameras · "
        f"{int(filtered_cameras['frame_count'].sum()):,} images · "
        f"{start_hour:02d}:00–{end_hour:02d}:00"
    )

    tab_overview, tab_relationships = st.tabs(
        ["Zone comparison and map", "Relationships and camera details"]
    )
    with tab_overview:
        st.header("Side-by-side summary")
        render_zone_kpis(filtered_cameras)

        st.header("Camera locations and metrics")
        map_sides = [
            side
            for side in ZONE_LABELS.values()
            if side in filtered_cameras["zone_label"].unique()
        ]
        if overlay_sides or len(map_sides) < 2:
            render_map(
                filtered_cameras,
                show_camera,
                show_districts,
                show_carbon,
                carbon_overlay,
                district_shading,
                map_style,
                value_range=map_value_range,
                chart_key="camera_map_overlay",
            )
        else:
            map_columns = st.columns(2)
            for side, column in zip(map_sides, map_columns):
                with column:
                    st.subheader(f"{side} side")
                    render_map(
                        filtered_cameras.loc[
                            filtered_cameras["zone_label"] == side
                        ],
                        show_camera,
                        show_districts,
                        show_carbon,
                        carbon_overlay,
                        district_shading,
                        map_style,
                        value_range=map_value_range,
                        chart_key=f"camera_map_{_district_key(side)}",
                        chart_height=470,
                    )

        render_map_legend(
            show_districts,
            show_carbon,
            show_camera,
            district_shading,
            carbon_overlay,
        )
        render_vehicle_summary(filtered_cameras)
        render_land_tier_comparison(filtered_cameras)

    with tab_relationships:
        render_relationships(filtered_cameras)
        render_detail_table(filtered_cameras)

    with st.expander("Methodology and limitations"):
        st.markdown(
            """
            - Vehicle detections are image observations, not unique vehicles passing a road.
            - CO2 proxy (g/km) uses vehicle counts and the Gold emission factors. It is not actual
              CO2 mass; actual emissions require vehicle distance or VKT.
            - The accumulated proxy sums hourly averages across sampled images and is only a
              comparison index, not emitted grams.
            - Land prices are matched to camera locations. District averages summarize selected
              cameras rather than all land parcels in a district.
            - The hourly Gold export has no date field. The time filter aggregates the available
              capture period by hour of day.
            - Scatter and correlation results use cameras as observations (up to n=22) and are
              exploratory, not causal.
            """
        )
        st.caption(
            "Gold tables: `exports/gold_dashboard_summary.csv` and "
            "`exports/gold_hourly_carbon_summary.csv`. Source data is read-only; "
            "dashboard filtering and aggregation are performed in memory."
        )
        st.caption(
            "District boundaries: Bangkok Metropolitan Administration 50-district "
            "shapefile provided for this project; source metadata does not specify a license."
        )


if __name__ == "__main__":
    main()
