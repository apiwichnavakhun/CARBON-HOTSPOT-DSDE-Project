from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pydeck as pdk
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parent.parent
GOLD_DIRS = (ROOT_DIR / "data" / "gold", ROOT_DIR / "exports")
EVENTS_PATH = ROOT_DIR / "raw_data" / "vehicle_counts.csv"
CAMERA_INFO_PATH = ROOT_DIR / "raw_data" / "cctv_info.csv"
DISTRICT_BOUNDARY_PATH = ROOT_DIR / "data" / "gold" / "bangkok_districts.geojson"
DISTRICT_POPULATION_PATH = ROOT_DIR / "exports" / "gold_district_population_summary.csv"
MAP_LAYERS = ["CO2 proxy", "Land price", "Population density"]

ZONE_LABELS = {
    "phranakhon": "Phra Nakhon",
    "thon": "Thonburi",
}
ZONE_COLORS = {
    # Categorical slots 1-2 with CVD-safe separation.
    "Phra Nakhon": "#257de0",  # = CI_BLUE
    "Thonburi": "#f47230",     # = CI_ORANGE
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
    "subdistrict_pop_total",
    "district_pop_total",
    "district_pop_density_per_km2",
]
# Measures the sidebar "Compare" picker can put on each axis: label -> (column, unit, number format).
COMPARE_METRICS = {
    "CO2 proxy": ("avg_co2_g_per_km", "g/km per image", ",.0f"),
    "Land price": ("land_price_thb_per_sqwah", "THB/sq.wah", ",.0f"),
    # Density rather than head count, so large and small districts compare fairly.
    "Population density": ("district_pop_density_per_km2", "people/km², district", ",.0f"),
}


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


def _ring_area_km2(ring: list) -> float:
    """Planar area of a lon/lat ring (equirectangular at Bangkok's latitude; ~1-2% error)."""
    lat0 = np.radians(13.75)
    earth_km = 6371.0088
    xs = [np.radians(lon) * earth_km * np.cos(lat0) for lon, _ in ring]
    ys = [np.radians(lat) * earth_km for _, lat in ring]
    return abs(sum(xs[i] * ys[i - 1] - xs[i - 1] * ys[i] for i in range(len(xs)))) / 2


def _geometry_area_km2(geometry: dict) -> float:
    polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
    return sum(
        _ring_area_km2(polygon[0]) - sum(_ring_area_km2(hole) for hole in polygon[1:])
        for polygon in polygons
    )


@st.cache_data(show_spinner=False)
def load_district_population() -> dict[str, dict[str, float]]:
    """district_id -> population and density for all 50 districts.

    The Gold table only has an official area for districts with cameras, so the
    area of the others is measured from the district boundary polygon.
    """
    if not DISTRICT_POPULATION_PATH.exists():
        return {}
    population = pd.read_csv(DISTRICT_POPULATION_PATH, encoding="utf-8-sig", dtype={"rcode": str})
    areas = {
        str(feature["properties"].get("district_id")): _geometry_area_km2(feature["geometry"])
        for feature in load_district_boundaries()["features"]
    }
    result = {}
    for row in population.itertuples(index=False):
        area = row.district_area_km2 if pd.notna(row.district_area_km2) else areas.get(row.rcode)
        if not area:
            continue
        result[row.rcode] = {
            "population": float(row.district_pop_total),
            "density": float(row.district_pop_total) / float(area),
        }
    return result


@st.cache_data(show_spinner=False)
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    camera = _read_table("gold_camera_carbon_summary")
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
        "gold_camera_carbon_summary",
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
        raise ValueError("gold_camera_carbon_summary must contain one row per camera_id")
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
    metrics["avg_heavy_vehicles"] = metrics["avg_buses"] + metrics["avg_trucks"]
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
    population = load_district_population()
    if district_shading == "Population density":
        metric_column = "district_avg_co2_proxy"  # unused for colour; population is coloured per feature below
        low_color, high_color = (237, 231, 250), (74, 38, 148)
    elif district_shading == "Land price":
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
        district_population = population.get(str(properties.get("district_id")))
        if district_shading == "Population density":
            fill = (
                _rgb_gradient(
                    pd.Series([district_population["density"]]), low_color, high_color,
                    alpha=175, value_range=value_range,
                )[0]
                if district_population
                else [255, 255, 255, 0]
            )
        else:
            fill = district["fill_color"] if district else [255, 255, 255, 0]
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
                "fill_color": fill,
                "district_pop_density": (
                    _format_metric(district_population["density"], 0) if district_population else "Not available"
                ),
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
    plot_data["district_pop_density"] = plot_data["district_pop_density_per_km2"].map(
        lambda value: _format_metric(value, 0)
    )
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
            "Population density: {district_pop_density} people/km²<br/>"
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
        # Page scroll should scroll the page; zoom with the +/- buttons or drag to pan.
        views=[pdk.View(type="MapView", controller={"scrollZoom": False, "dragPan": True})],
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
        if district_shading == "Population density":
            items.append("District fill: darker purple = more people per km² (all 50 districts)")
        elif district_shading == "Land price":
            items.append("District fill: darker green = higher land price")
        else:
            items.append("District fill: darker red = higher CO2 proxy")
    if show_carbon:
        items.append(
            "CO2 heatmap around cameras" if carbon_overlay == "Heatmap"
            else "Circle size = CO2 proxy at each camera"
        )
    if show_camera:
        items.append("Gray dots = cameras")
    if items:
        st.caption(" · ".join(items) + ". Based on 22 sampled cameras, not a city-wide estimate.")


def _finding_tile(column, label: str, value: str, note: str) -> None:
    with column:
        with st.container(border=True):
            st.caption(label)
            st.markdown(f"### {value}")
            st.caption(note)


def render_key_findings(
    camera_data: pd.DataFrame, factors: dict[str, float], x_label: str, y_label: str
) -> None:
    """Four plain-language takeaways, each backed by a chart further down."""
    zone = summarize_groups(camera_data, ["zone_label"]).set_index("zone_label")
    tiles = st.columns(4)

    if {"Phra Nakhon", "Thonburi"} <= set(zone.index):
        ratio = zone.loc["Thonburi", "avg_co2_per_image"] / zone.loc["Phra Nakhon", "avg_co2_per_image"]
        _finding_tile(
            tiles[0], "Thonburi vs Phra Nakhon", f"{ratio:.1f}× CO2",
            f"{zone.loc['Thonburi', 'avg_co2_per_image']:,.0f} vs "
            f"{zone.loc['Phra Nakhon', 'avg_co2_per_image']:,.0f} g/km per image",
        )
    else:
        only = zone.index[0]
        _finding_tile(tiles[0], only, f"{zone.loc[only, 'avg_co2_per_image']:,.0f} g/km", "CO2 proxy per image")

    top = camera_data.nlargest(1, "avg_co2_g_per_km").iloc[0]
    _finding_tile(
        tiles[1], "Biggest hotspot", f"Camera {top['camera_id']}",
        f"{top['district_en']} · {top['avg_co2_g_per_km']:,.0f} g/km",
    )

    counts = {v: camera_data[VEHICLE_COLUMNS["buses" if v == "bus" else f"{v}s"][0]].mean() for v in VEHICLE_TYPES}
    co2 = {v: counts[v] * factors.get(v, 0) for v in VEHICLE_TYPES}
    heavy_count = (counts["bus"] + counts["truck"]) / sum(counts.values())
    heavy_co2 = (co2["bus"] + co2["truck"]) / sum(co2.values())
    _finding_tile(
        tiles[2], "Buses + trucks", f"{heavy_co2:.0%} of CO2",
        f"from only {heavy_count:.0%} of vehicles seen",
    )

    x = camera_data[COMPARE_METRICS[x_label][0]].to_numpy(dtype=float)
    y = camera_data[COMPARE_METRICS[y_label][0]].to_numpy(dtype=float)
    if len(camera_data) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0:
        r = float(np.corrcoef(x, y)[0, 1])
        _finding_tile(
            tiles[3], f"{x_label} vs {y_label}", f"r = {r:.2f}",
            "no clear link" if abs(r) < 0.1
            else f"higher {_lower_label(x_label)} → {'lower' if r < 0 else 'higher'} {_lower_label(y_label)}",
        )


def render_zone_kpis(camera_data: pd.DataFrame) -> pd.DataFrame:
    """Compact side-by-side table: one row per measure, one column per side."""
    zone_summary = summarize_groups(camera_data, ["zone_label"])
    if zone_summary.empty:
        st.info("No data matches the selected filters.")
        return zone_summary
    zone = zone_summary.set_index("zone_label")
    sides = [side for side in ZONE_LABELS.values() if side in zone.index]
    rows = [
        ("Cameras", "camera_count", "{:,.0f}"),
        ("Average land price (THB/sq.wah)", "avg_land_price", "{:,.0f}"),
        ("Vehicles per image", "avg_vehicles_per_image", "{:,.1f}"),
        ("CO2 proxy per image (g/km)", "avg_co2_per_image", "{:,.0f}"),
    ]
    header = "".join(
        f'<th><span class="dot" style="background:{ZONE_COLORS[side]}"></span>{side}</th>' for side in sides
    )
    if len(sides) == 2:
        header += "<th>Thonburi vs Phra Nakhon</th>"
    body = ""
    for label, column, fmt in rows:
        cells = "".join(f"<td>{fmt.format(zone.loc[side, column])}</td>" for side in sides)
        if len(sides) == 2:
            base = zone.loc["Phra Nakhon", column]
            change = (zone.loc["Thonburi", column] / base - 1) if base else np.nan
            cells += f"<td class='muted'>{change:+.0%}</td>" if column != "camera_count" else "<td class='muted'>–</td>"
        body += f"<tr><td class='label'>{label}</td>{cells}</tr>"
    st.markdown(
        f"""
        <style>
        .side-table {{ width: 100%; border-collapse: collapse; font-size: 0.95rem; }}
        .side-table th, .side-table td {{ padding: 0.55rem 0.75rem; text-align: right;
            border-bottom: 1px solid #E2E8F0; color: #0F172A; }}
        .side-table th {{ font-weight: 600; }}
        .side-table td.label, .side-table th:first-child {{ text-align: left; color: #64748B; }}
        .side-table td.muted {{ color: #64748B; }}
        .side-table .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%;
            margin-right: 6px; vertical-align: middle; }}
        </style>
        <table class="side-table"><thead><tr><th></th>{header}</tr></thead><tbody>{body}</tbody></table>
        """,
        unsafe_allow_html=True,
    )
    return zone_summary


# ---------------------------------------------------------------------------
# Chart styling
# Encoding follows channel effectiveness (Munzner): every quantity sits on a
# position/length scale that shares a baseline; color hue is spent only on the
# categorical "side" identity (2 validated hues), never on magnitude.
# ---------------------------------------------------------------------------
# ---- Dashboard CI (one palette for every chart; the map keeps its own scales) ----
# Neutrals follow the Streamlit theme in dashboard/.streamlit/config.toml (slate text on light surface).
TEXT_PRIMARY = "#0F172A"      # slate-900, theme textColor
TEXT_SECONDARY = "#64748B"    # slate-500
GRID_COLOR = "#E2E8F0"        # slate-200 hairlines
MUTED_MARK = "#CBD5E1"        # slate-300, de-emphasised marks
# Dashboard CI = one blue/orange pair (validated for colour-blind separation).
# Charts split by side use it as Phra Nakhon (blue) / Thonburi (orange); charts that pool both
# sides use blue for the base measure and orange for CO2, the measure the story is about.
CI_BLUE = "#257de0"
CI_ORANGE = "#f47230"
EMPHASIS_MARK = CI_ORANGE
VEHICLE_TYPES = ["car", "motorcycle", "bus", "truck"]
VEHICLE_LABELS = {
    "car": "Cars",
    "motorcycle": "Motorcycles",
    "bus": "Buses",
    "truck": "Trucks",
}
TIER_ORDER = [
    "Low (<45k)",
    "Medium (45k-80k)",
    "High (80k-150k)",
    "Prime CBD (>=150k)",
]


def _style_figure(fig: go.Figure, height: int, legend: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        font=dict(color=TEXT_SECONDARY, size=13),
        title=None,
        margin=dict(l=8, r=24, t=16 if not legend else 44, b=8),
        plot_bgcolor="white",
        paper_bgcolor="white",
        showlegend=legend,
        legend=dict(
            orientation="h",
            x=0,
            xanchor="left",
            y=1.02,
            yanchor="bottom",
            title=None,
            font=dict(color=TEXT_PRIMARY),
        ),
        hoverlabel=dict(bgcolor="white", font=dict(color=TEXT_PRIMARY), bordercolor=GRID_COLOR),
    )
    axis_style = dict(
        gridcolor=GRID_COLOR,
        gridwidth=1,
        zeroline=False,
        linecolor=GRID_COLOR,
        tickfont=dict(color=TEXT_SECONDARY),
        title_font=dict(color=TEXT_SECONDARY),
    )
    fig.update_xaxes(**axis_style)
    fig.update_yaxes(**axis_style)
    return fig


def _chart_heading(title: str, subtitle: str) -> None:
    """Insight-first heading: the title states the finding, the subtitle says what is plotted."""
    st.markdown(f"#### {title}")
    st.caption(subtitle)


def _emission_factors(camera: pd.DataFrame) -> dict[str, float]:
    """g CO2/km per vehicle, recovered from the Gold per-type columns (silver.vehicle_emission_factors)."""
    factors = {}
    for vehicle in VEHICLE_TYPES:
        count_column = f"avg_{vehicle}s" if vehicle != "bus" else "avg_buses"
        co2_column = f"co2_{vehicle}_g_per_km"
        if co2_column not in camera.columns or camera[count_column].sum() == 0:
            continue
        factors[vehicle] = float(camera[co2_column].sum() / camera[count_column].sum())
    return factors


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    hex_color = hex_color.lstrip("#")
    red, green, blue = (int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({red},{green},{blue},{alpha})"


def render_hourly_profile(hourly: pd.DataFrame, zones: list[str], selected_hours: list[int]) -> None:
    data = hourly.loc[hourly["hour"].isin(selected_hours)].copy()
    data["zone_label"] = data["zone_side"].map(ZONE_LABELS).fillna(data["zone_side"].str.title())
    data = data.loc[data["zone_label"].isin(zones)]
    if data.empty:
        st.info("No hourly data for this selection.")
        return
    data["weighted"] = data["avg_co2_g_per_km"] * data["frame_count"]
    profile = data.groupby(["zone_label", "hour"], as_index=False).agg(
        weighted=("weighted", "sum"), frames=("frame_count", "sum")
    )
    profile["co2"] = profile["weighted"] / profile["frames"].replace(0, np.nan)
    wide = profile.pivot(index="hour", columns="zone_label", values="co2").sort_index()
    both = {"Phra Nakhon", "Thonburi"} <= set(wide.columns)

    # Focal point: the hour where the gap between the two sides is widest.
    if both:
        gap = (wide["Thonburi"] - wide["Phra Nakhon"]).dropna()
        focus_hour = int(gap.idxmax())
        focus_ratio = wide.loc[focus_hour, "Thonburi"] / wide.loc[focus_hour, "Phra Nakhon"]
        ratio = wide["Thonburi"].mean() / wide["Phra Nakhon"].mean()
        title = f"Thonburi stays about {ratio:.1f}× higher than Phra Nakhon all day"
        subtitle = (
            "Average CO2 proxy per image (g/km) by hour. Shaded area = the gap between the two sides. "
            "The drop after 18:00 may partly reflect weaker detection in low light."
        )
    else:
        focus_hour = int(wide.max(axis=1).idxmax())
        title = "CO2 proxy through the day"
        subtitle = "Average CO2 proxy per image (g/km) by hour."
    _chart_heading(title, subtitle)

    fig = go.Figure()
    ordered = [zone for zone in ("Phra Nakhon", "Thonburi") if zone in wide.columns]
    for index, zone in enumerate(ordered):
        series = wide[zone].dropna()
        fig.add_trace(
            go.Scatter(
                x=series.index,
                y=series.values,
                name=zone,
                mode="lines",
                line=dict(color=ZONE_COLORS[zone], width=2.5),
                fill="tonexty" if both and index == 1 else None,
                fillcolor=_hex_to_rgba(ZONE_COLORS["Thonburi"], 0.12),
                hovertemplate=f"<b>{zone}</b> · %{{x:02d}}:00<br>%{{y:,.0f}} g/km<extra></extra>",
            )
        )
        fig.add_annotation(
            x=series.index[-1], y=series.values[-1], text=zone, showarrow=False,
            xanchor="left", xshift=8, yshift=9 if zone == "Thonburi" else -9,
            font=dict(color=TEXT_PRIMARY, size=12),
        )

    # Emphasise only the focus hour: dots + one callout, everything else stays quiet.
    focus_values = wide.loc[focus_hour, ordered]
    for zone in ordered:
        fig.add_trace(
            go.Scatter(
                x=[focus_hour], y=[focus_values[zone]], mode="markers", showlegend=False,
                marker=dict(size=11, color=ZONE_COLORS[zone], line=dict(color="white", width=2)),
                hoverinfo="skip",
            )
        )
    if both:
        fig.add_annotation(
            x=focus_hour, y=focus_values["Thonburi"],
            text=(
                f"<b>Widest gap at {focus_hour:02d}:00</b><br>"
                f"{focus_values['Thonburi']:,.0f} vs {focus_values['Phra Nakhon']:,.0f} g/km "
                f"({focus_ratio:.1f}×)"
            ),
            showarrow=True, arrowhead=0, arrowwidth=1, arrowcolor=TEXT_SECONDARY,
            ax=0, ay=-48, align="center", font=dict(color=TEXT_PRIMARY, size=12),
            bgcolor="white",
        )

    hours = sorted(wide.index)
    fig.update_xaxes(
        tickmode="array", tickvals=hours, ticktext=[f"{hour:02d}" for hour in hours],
        title="Hour of day", range=[min(hours) - 0.4, max(hours) + 1.8], showgrid=False,
    )
    y_max = float(np.nanmax(wide.values))
    fig.update_yaxes(title="CO2 proxy (g/km)", tickformat=",", range=[0, y_max * 1.3], nticks=5)
    _style_figure(fig, height=380, legend=False)
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)


VEHICLE_SHARE_COLOR = CI_BLUE   # share of vehicles seen
CO2_SHARE_COLOR = CI_ORANGE     # share of CO2 (the measure the story is about)


def render_vehicle_contribution(camera_data: pd.DataFrame, factors: dict[str, float]) -> None:
    rows = []
    for vehicle in VEHICLE_TYPES:
        count_column = VEHICLE_COLUMNS["buses" if vehicle == "bus" else f"{vehicle}s"][0]
        count = camera_data[count_column].mean()
        rows.append(
            {
                "vehicle": VEHICLE_LABELS[vehicle],
                "count": count,
                "factor": factors.get(vehicle, np.nan),
                "co2": count * factors.get(vehicle, np.nan),
            }
        )
    shares = pd.DataFrame(rows)
    shares["count_share"] = shares["count"] / shares["count"].sum()
    shares["co2_share"] = shares["co2"] / shares["co2"].sum()
    shares = shares.sort_values("count_share", ascending=True)  # most common vehicle on top

    heavy = shares.loc[shares["vehicle"].isin(["Buses", "Trucks"])]
    car_factor = shares.loc[shares["vehicle"] == "Cars", "factor"].iloc[0]
    truck_factor = shares.loc[shares["vehicle"] == "Trucks", "factor"].iloc[0]
    _chart_heading(
        f"Trucks and buses are only {heavy['count_share'].sum():.0%} of vehicles "
        f"but make {heavy['co2_share'].sum():.0%} of the CO2",
        f"For each vehicle type: its share of vehicles seen vs its share of CO2. "
        f"One truck emits about {truck_factor / car_factor:.0f}× a car per km "
        f"({truck_factor:,.0f} vs {car_factor:,.0f} g/km).",
    )

    fig = go.Figure()
    # Horizontal grouped bars draw the first trace at the bottom of each group,
    # so CO2 goes first to keep "vehicles seen" on top.
    for column, name, color in (
        ("co2_share", "% of CO2 emitted", CO2_SHARE_COLOR),
        ("count_share", "% of vehicles seen", VEHICLE_SHARE_COLOR),
    ):
        fig.add_trace(
            go.Bar(
                y=shares["vehicle"], x=shares[column], name=name, orientation="h",
                marker=dict(color=color, cornerradius=4),
                text=shares[column].map(lambda value: f"{value:.0%}"),
                textposition="outside", textfont=dict(color=TEXT_PRIMARY, size=13), cliponaxis=False,
                customdata=np.stack([shares["count"], shares["factor"]], axis=-1),
                hovertemplate=(
                    f"<b>%{{y}}</b><br>{name}: %{{x:.1%}}"
                    "<br>Avg per image: %{customdata[0]:.2f} vehicles"
                    "<br>Emission factor: %{customdata[1]:,.0f} g/km<extra></extra>"
                ),
            )
        )
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.1)
    fig.update_xaxes(range=[0, 0.9], tickformat=".0%", showgrid=True, title=None, nticks=5)
    fig.update_yaxes(showgrid=False, title=None, tickfont=dict(size=13, color=TEXT_PRIMARY))
    _style_figure(fig, height=340)
    fig.update_layout(legend=dict(traceorder="reversed"))
    st.plotly_chart(fig, use_container_width=True)


def render_land_tier_comparison(camera_data: pd.DataFrame) -> None:
    valid = camera_data.dropna(subset=["land_price_tier"]).copy()
    if valid.empty:
        st.info("No land-price tiers are available for this selection.")
        return
    tiers = valid.groupby("land_price_tier", as_index=False).agg(
        cameras=("camera_id", "nunique"), co2=("avg_co2_g_per_km", "mean")
    )
    tiers["order"] = tiers["land_price_tier"].map({tier: i for i, tier in enumerate(TIER_ORDER)})
    tiers = tiers.sort_values("order")  # cheapest -> most expensive, left to right
    focus_tier = tiers.loc[tiers["co2"].idxmax(), "land_price_tier"]

    low = tiers.loc[tiers["land_price_tier"] == TIER_ORDER[0], "co2"]
    prime = tiers.loc[tiers["land_price_tier"] == TIER_ORDER[-1], "co2"]
    if not low.empty and not prime.empty and prime.iloc[0] > 0:
        title = f"CO2 falls as land gets pricier: cheapest land emits {low.iloc[0] / prime.iloc[0]:.1f}× the Prime CBD"
    else:
        title = "CO2 proxy falls as land gets more expensive"
    _chart_heading(
        title,
        "Average CO2 proxy per camera (g/km) by land-price tier, cheapest to most expensive. "
        "n = cameras in each tier.",
    )

    line_color = CI_ORANGE
    tick_text = [
        f"{tier.split(' (')[0]}<br><span style='font-size:11px'>{tier[tier.find('('):]} · n={n}</span>"
        for tier, n in zip(tiers["land_price_tier"], tiers["cameras"])
    ]
    fig = go.Figure(
        go.Scatter(
            x=tiers["land_price_tier"], y=tiers["co2"], mode="lines+markers+text",
            line=dict(color=line_color, width=3),
            fill="tozeroy", fillcolor=_hex_to_rgba(line_color, 0.08),
            marker=dict(
                size=[14 if t == focus_tier else 10 for t in tiers["land_price_tier"]],
                color=line_color, line=dict(color="white", width=2),
            ),
            text=[f"<b>{v:,.0f}</b>" if t == focus_tier else f"{v:,.0f}"
                  for v, t in zip(tiers["co2"], tiers["land_price_tier"])],
            textposition="top center", textfont=dict(color=TEXT_PRIMARY, size=13),
            customdata=tiers["cameras"], cliponaxis=False,
            hovertemplate="<b>%{x}</b><br>CO2 proxy: %{y:,.0f} g/km<br>Cameras: %{customdata}<extra></extra>",
        )
    )
    fig.update_xaxes(
        title=None, showgrid=False, tickmode="array", tickvals=tiers["land_price_tier"], ticktext=tick_text,
        range=[-0.4, len(tiers) - 0.6],  # breathing room so end points and labels aren't clipped
    )
    fig.update_yaxes(title="CO2 proxy (g/km)", tickformat=",", range=[0, tiers["co2"].max() * 1.25], nticks=5)
    _style_figure(fig, height=320, legend=False)
    st.plotly_chart(fig, use_container_width=True)


def render_top_hotspots_by_side(camera_data: pd.DataFrame) -> None:
    """Every camera on each side, ranked high to low, in two panels sharing one y scale."""
    zones = [zone for zone in ZONE_LABELS.values() if zone in camera_data["zone_label"].unique()]
    ranked = {
        zone: camera_data.loc[camera_data["zone_label"] == zone]
        .sort_values("avg_co2_g_per_km", ascending=False)
        .reset_index(drop=True)
        for zone in zones
    }
    medians = {zone: float(frame["avg_co2_g_per_km"].median()) for zone, frame in ranked.items()}

    if {"Phra Nakhon", "Thonburi"} <= set(zones):
        pn = ranked["Phra Nakhon"]["avg_co2_g_per_km"].to_numpy()
        tb = ranked["Thonburi"]["avg_co2_g_per_km"].to_numpy()
        common = min(len(pn), len(tb))
        tb_wins = int((tb[:common] > pn[:common]).sum())
        ratio = medians["Thonburi"] / medians["Phra Nakhon"]
        if pn[0] > tb[0] and tb_wins == common - 1:
            title = (
                f"Phra Nakhon has the single biggest hotspot, but rank for rank Thonburi is higher "
                f"everywhere else (median {ratio:.1f}×)"
            )
        else:
            title = f"Thonburi's typical camera is {ratio:.1f}× Phra Nakhon's (median CO2 proxy)"
        subtitle = (
            f"Every camera on each side, ranked from highest to lowest CO2 proxy (g/km): "
            f"{len(pn)} in Phra Nakhon, {len(tb)} in Thonburi. Both panels share one scale; "
            "the dashed line is each side's median."
        )
    else:
        title = f"All {len(ranked[zones[0]])} cameras in {zones[0]}, ranked"
        subtitle = "Cameras ranked by CO2 proxy per image (g/km). The dashed line is the median."
    _chart_heading(title, subtitle)

    counts = [len(ranked[zone]) for zone in zones]
    fig = make_subplots(
        rows=1, cols=len(zones), shared_yaxes=True, horizontal_spacing=0.05,
        column_widths=counts, subplot_titles=[f"<b>{zone}</b>" for zone in zones],
    )
    for col, zone in enumerate(zones, start=1):
        frame = ranked[zone]
        tick_text = [
            f"<b>#{rank + 1}</b><br>{camera}" for rank, camera in enumerate(frame["camera_id"])
        ]
        fig.add_trace(
            go.Bar(
                x=tick_text, y=frame["avg_co2_g_per_km"], name=zone, showlegend=False,
                marker=dict(color=ZONE_COLORS[zone], cornerradius=4),
                text=[f"{value:,.0f}" for value in frame["avg_co2_g_per_km"]],
                textposition="outside", textfont=dict(color=TEXT_PRIMARY, size=11), cliponaxis=False,
                customdata=np.stack(
                    [frame["camera_id"], frame["location"], frame["avg_total_vehicles"], frame["district_en"]],
                    axis=-1,
                ),
                hovertemplate=(
                    f"<b>{zone}</b> · camera %{{customdata[0]}} · %{{customdata[3]}}<br>%{{customdata[1]}}"
                    "<br>CO2 proxy: %{y:,.0f} g/km<br>Vehicles/image: %{customdata[2]:.1f}<extra></extra>"
                ),
            ),
            row=1, col=col,
        )
        fig.add_hline(
            y=medians[zone], line=dict(color=TEXT_SECONDARY, width=1.5, dash="dash"),
            annotation_text=f"median {medians[zone]:,.0f}", annotation_position="top right",
            annotation_font=dict(color=TEXT_SECONDARY, size=12), row=1, col=col,
        )
        fig.update_xaxes(
            tickfont=dict(size=11, color=TEXT_SECONDARY), tickangle=0, showgrid=False,
            title=dict(text="rank / camera", font=dict(size=11, color=TEXT_SECONDARY)), row=1, col=col,
        )
    y_max = max(frame["avg_co2_g_per_km"].max() for frame in ranked.values())
    fig.update_layout(bargap=0.25)
    fig.update_yaxes(range=[0, y_max * 1.12], tickformat=",", nticks=6)
    fig.update_yaxes(title="CO2 proxy (g/km)", row=1, col=1)
    fig.update_annotations(selector=dict(text=f"<b>{zones[0]}</b>"), font=dict(size=15, color=TEXT_PRIMARY))
    if len(zones) > 1:
        fig.update_annotations(selector=dict(text=f"<b>{zones[1]}</b>"), font=dict(size=15, color=TEXT_PRIMARY))
    _style_figure(fig, height=480, legend=False)
    fig.update_layout(margin=dict(t=44))
    st.plotly_chart(fig, use_container_width=True)


def _lower_label(label: str) -> str:
    """Lower-case a metric label for use mid-sentence, keeping acronyms like CO2."""
    return label if label[:2].isupper() else label[0].lower() + label[1:]


def _metric_axis_title(label: str) -> str:
    unit = COMPARE_METRICS[label][1]
    return f"{label} ({unit})" if unit else label


def _correlation_sentence(x_label: str, y_label: str, r: float) -> str:
    if abs(r) < 0.1:
        return f"No clear link between {_lower_label(x_label)} and {_lower_label(y_label)}"
    strength = "Strong" if abs(r) >= 0.6 else "Moderate" if abs(r) >= 0.3 else "Weak"
    direction = "lower" if r < 0 else "higher"
    return f"{strength} link: higher {_lower_label(x_label)} goes with {direction} {_lower_label(y_label)}"


def render_relationships(camera_data: pd.DataFrame, x_label: str, y_label: str) -> None:
    x_column, _, x_fmt = COMPARE_METRICS[x_label]
    y_column, _, y_fmt = COMPARE_METRICS[y_label]
    valid = camera_data.dropna(subset=[x_column, y_column]).copy()
    if valid.empty:
        st.info(f"{x_label} or {y_label} is unavailable for this selection.")
        return
    x = valid[x_column].to_numpy(dtype=float)
    y = valid[y_column].to_numpy(dtype=float)
    correlation = np.nan
    if len(valid) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0:
        correlation = float(np.corrcoef(x, y)[0, 1])

    if np.isfinite(correlation):
        title = f"{_correlation_sentence(x_label, y_label, correlation)} (r = {correlation:.2f}, n = {len(valid)})"
    else:
        title = f"{x_label} vs {y_label}"
    subtitle = "One dot per camera. Line is a least-squares fit; exploratory only, not causal."
    if "Population density" in (x_label, y_label):
        subtitle += " Population density is per district, so cameras in the same district share a value."
    _chart_heading(title, subtitle)

    x_title, y_title = _metric_axis_title(x_label), _metric_axis_title(y_label)
    fig = go.Figure()
    for zone in [zone for zone in ZONE_LABELS.values() if zone in valid["zone_label"].unique()]:
        subset = valid.loc[valid["zone_label"] == zone]
        fig.add_trace(
            go.Scatter(
                x=subset[x_column], y=subset[y_column], name=zone, mode="markers",
                marker=dict(size=11, color=ZONE_COLORS[zone], opacity=0.85, line=dict(color="white", width=2)),
                customdata=np.stack([subset["camera_id"], subset["district_en"]], axis=-1),
                hovertemplate=(
                    "<b>Camera %{customdata[0]}</b> · %{customdata[1]}"
                    f"<br>{x_label}: %{{x:{x_fmt}}}<br>{y_label}: %{{y:{y_fmt}}}<extra></extra>"
                ),
            )
        )
    if np.isfinite(correlation):
        slope, intercept = np.polyfit(x, y, 1)
        line_x = np.linspace(x.min(), x.max(), 50)
        fig.add_trace(
            go.Scatter(
                x=line_x, y=slope * line_x + intercept, mode="lines", name="Trend",
                line=dict(color=TEXT_PRIMARY, width=2), hoverinfo="skip",
            )
        )
    top = valid.nlargest(1, y_column).iloc[0]
    fig.add_annotation(
        x=top[x_column], y=top[y_column],
        text=f"<b>Highest {_lower_label(y_label)}: camera {top['camera_id']}</b><br>{top['district_en']}",
        showarrow=True, arrowhead=0, arrowwidth=1, arrowcolor=TEXT_SECONDARY,
        ax=60, ay=10, xanchor="left", align="left", font=dict(color=TEXT_PRIMARY, size=12), bgcolor="white",
    )
    fig.update_xaxes(title=x_title, tickformat=",")
    fig.update_yaxes(title=y_title, tickformat=",", rangemode="tozero")
    _style_figure(fig, height=420)
    st.plotly_chart(fig, use_container_width=True)

    render_side_distributions(
        valid, tuple(dict.fromkeys((y_label, x_label, "Population density")))
    )


def _kde(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Gaussian kernel density (Silverman bandwidth), scaled so the curve's peak is 1."""
    values = values[np.isfinite(values)]
    if len(values) < 2 or np.std(values) == 0:
        return np.zeros_like(grid)
    bandwidth = 1.06 * np.std(values, ddof=1) * len(values) ** (-1 / 5)
    density = np.exp(-0.5 * ((grid[:, None] - values[None, :]) / bandwidth) ** 2).sum(axis=1)
    return density / density.max()


def render_side_distributions(camera_data: pd.DataFrame, labels: tuple[str, ...]) -> None:
    zones = [zone for zone in ZONE_LABELS.values() if zone in camera_data["zone_label"].unique()]
    medians = {
        label: {zone: camera_data.loc[camera_data["zone_label"] == zone, COMPARE_METRICS[label][0]].median()
                for zone in zones}
        for label in labels
    }
    st.markdown("#### How the two sides are distributed")
    notes = []
    for label in labels:
        if {"Phra Nakhon", "Thonburi"} <= set(zones):
            higher = max(zones, key=lambda zone: medians[label][zone])
            notes.append(f"{_lower_label(label)} is typically higher in {higher}")
    st.caption(
        "Smoothed distribution of cameras on each side (Phra Nakhon on top, Thonburi below, same scale). "
        "Line = median. " + (("; ".join(notes)[:1].upper() + "; ".join(notes)[1:] + ".") if notes else "")
    )

    columns = st.columns(len(labels))
    for column, label in zip(columns, labels):
        metric, _, fmt = COMPARE_METRICS[label]
        values = camera_data[metric].to_numpy(dtype=float)
        spread = np.nanmax(values) - np.nanmin(values)
        grid = np.linspace(max(0.0, np.nanmin(values) - 0.25 * spread), np.nanmax(values) + 0.25 * spread, 300)

        fig = make_subplots(rows=len(zones), cols=1, shared_xaxes=True, vertical_spacing=0.08)
        for row, zone in enumerate(zones, start=1):
            zone_values = camera_data.loc[camera_data["zone_label"] == zone, metric].to_numpy(dtype=float)
            curve = _kde(zone_values, grid)
            color = ZONE_COLORS[zone]
            fig.add_trace(
                go.Scatter(
                    x=grid, y=curve, mode="lines", name=zone, showlegend=False,
                    line=dict(color=color, width=2), fill="tozeroy", fillcolor=_hex_to_rgba(color, 0.25),
                    hovertemplate=f"<b>{zone}</b><br>{label}: %{{x:{fmt}}}<extra></extra>",
                ),
                row=row, col=1,
            )
            median_value = medians[label][zone]
            fig.add_shape(
                type="line", x0=median_value, x1=median_value, y0=0, y1=1.05,
                line=dict(color=TEXT_PRIMARY, width=2), row=row, col=1,
            )
            fig.add_annotation(
                x=median_value, y=1.05, text=f"median {median_value:{fmt}}", showarrow=False,
                xanchor="left", yanchor="bottom", xshift=4, font=dict(color=TEXT_PRIMARY, size=11),
                row=row, col=1,
            )
            fig.update_yaxes(
                title=dict(text=zone, font=dict(color=TEXT_PRIMARY, size=12)), showticklabels=False,
                showgrid=False, range=[0, 1.35], row=row, col=1,
            )
        fig.update_xaxes(showgrid=False)
        fig.update_xaxes(title=_metric_axis_title(label), tickformat=",", nticks=6, row=len(zones), col=1)
        _style_figure(fig, height=300, legend=False)
        fig.update_xaxes(showgrid=False)
        with column:
            st.plotly_chart(fig, use_container_width=True)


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
            "subdistrict_pop_total",
            "district_pop_density_per_km2",
        ]
        return camera_data[[column for column in columns if column in camera_data.columns]].copy()
    if level == "District":
        return summarize_groups(camera_data, ["zone_label", "district_en"])
    return summarize_groups(camera_data, ["zone_label"])


def render_detail_table(camera_data: pd.DataFrame) -> None:
    st.subheader("All cameras (table)")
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
        "subdistrict_pop_total": st.column_config.NumberColumn("Sub-district population", format="%,d"),
        "district_pop_density_per_km2": st.column_config.NumberColumn("District density (people/km²)", format="%,.0f"),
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
    st.title("Bangkok traffic carbon hotspots")
    st.markdown(
        "Vehicles counted on Bangkok traffic cameras (CCTV), turned into a **CO2 proxy** "
        "(vehicles in view × grams of CO2 each vehicle type emits per km). "
        "Higher means more traffic emissions around that camera, compared across "
        "Phra Nakhon (east bank) and Thonburi (west bank) and against land prices."
    )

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
        st.header("Time of day")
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
        st.header("Show on map")
        district_shading = st.radio(
            "District colour",
            MAP_LAYERS,
            key="map_layer",
            label_visibility="collapsed",
        )
        st.divider()
        map_options = st.expander("Map options", expanded=False)
    with map_options:
        overlay_sides = st.checkbox(
            "Both sides on one map",
            value=True,
            key="overlay_sides",
            help="Turn off to show Phra Nakhon and Thonburi on separate maps.",
        )
        map_style = st.selectbox(
            "Base map",
            list(MAP_STYLES),
            index=1,
            key="map_style",
        )

        show_districts = st.checkbox("District shading", value=True)
        show_carbon = st.checkbox("CO2 proxy overlay", value=True)
        carbon_overlay = st.radio(
            "CO2 display",
            ["Heatmap", "Proportional circles"],
            horizontal=True,
            key="carbon_overlay",
        )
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
    if district_shading == "Population density":
        district_values = pd.Series([d["density"] for d in load_district_population().values()], dtype=float)
    else:
        district_metric = (
            "land_price_thb_per_sqwah" if district_shading == "Land price" else "avg_co2_g_per_km"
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
        ["Overview", "Hotspots and comparisons"]
    )
    with tab_overview:
        render_key_findings(filtered_cameras, _emission_factors(camera), "Land price", "CO2 proxy")
        st.subheader("Phra Nakhon vs Thonburi")
        render_zone_kpis(filtered_cameras)

        st.subheader("Where the cameras are")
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
        st.subheader("What drives the CO2 proxy")
        render_hourly_profile(hourly, selected_zones, selected_hours)
        contribution_column, tier_column = st.columns(2, gap="large")
        with contribution_column:
            render_vehicle_contribution(filtered_cameras, _emission_factors(camera))
        with tier_column:
            render_land_tier_comparison(filtered_cameras)

    with tab_relationships:
        render_top_hotspots_by_side(filtered_cameras)
        render_relationships(filtered_cameras, "Land price", "CO2 proxy")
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
            "Gold tables: `exports/gold_camera_carbon_summary.csv`, "
            "`exports/gold_hourly_carbon_summary.csv`, and "
            "`exports/gold_district_population_summary.csv`. Source data is read-only; "
            "dashboard filtering and aggregation are performed in memory."
        )
        st.caption(
            "District boundaries: Bangkok Metropolitan Administration 50-district "
            "shapefile provided for this project; source metadata does not specify a license."
        )


if __name__ == "__main__":
    main()
