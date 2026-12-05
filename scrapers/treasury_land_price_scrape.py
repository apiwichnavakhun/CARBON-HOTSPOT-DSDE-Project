"""
Scraper for Web 1 -> saves raw CSV to raw_data/web1/web1_land_price.csv
Source: The Treasury Department (กรมธนารักษ์) via Thailand Open Government Data (data.go.th CKAN API)
Dataset: ราคาประเมินที่ดิน กรุงเทพมหานคร (2,281,482 parcels, THB/sq.wah)

วิธีรัน:
    python scrapers/treasury_land_price_scrape.py
"""

import math
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

BKK = ZoneInfo("Asia/Bangkok")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CCTV_CSV = PROJECT_ROOT / "raw_data" / "cctv_info.csv"
CACHE_LAND_CSV = PROJECT_ROOT.parent / "data" / "raw" / "land_10_bangkok.csv"
OUTPUT_DIR = PROJECT_ROOT / "raw_data" / "web1"
OUTPUT_PATH = OUTPUT_DIR / "web1_land_price.csv"

CKAN_SEARCH_URL = "https://data.go.th/api/3/action/package_search"
HEADERS = {"User-Agent": "Mozilla/5.0 (DSDE-CEDT-2110403 CarbonHotspotProject)"}

FIELDNAMES = [
    "camera_id", "utm_easting", "utm_northing", "utmmap3", "utmmap4",
    "parcel_count_500m", "land_price_median_500m", "land_price_mean_500m",
    "land_price_min_500m", "land_price_max_500m",
    "parcel_count_2km", "land_price_median_2km", "land_price_mean_2km",
    "land_price_min_2km", "land_price_max_2km",
    "land_price_thb_per_sqwah", "land_price_resolution", "scraped_at",
]


def download_treasury_bangkok_csv(dest_path: Path) -> None:
    """Discover and download Bangkok appraised land valuation CSV via data.go.th CKAN API."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(
        CKAN_SEARCH_URL,
        params={"q": "ราคาประเมินที่ดิน กรุงเทพ", "rows": 5},
        headers=HEADERS,
        timeout=20,
    )
    resp.raise_for_status()

    download_url = None
    for pkg in resp.json().get("result", {}).get("results", []):
        for res in pkg.get("resources", []):
            if "land_10_bangkok.csv" in (res.get("url") or ""):
                download_url = res["url"]
                break
        if download_url:
            break

    if not download_url:
        raise RuntimeError("Could not locate land_10_bangkok.csv from data.go.th CKAN API")

    with requests.get(download_url, headers=HEADERS, stream=True, verify=False, timeout=120) as r:
        r.raise_for_status()
        with dest_path.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)


def latlon_to_utm47n(lat: float, lon: float) -> tuple[float, float]:
    """Convert WGS84 (lat, lon) degrees to UTM Zone 47N (easting, northing) meters."""
    a = 6378137.0
    f = 1 / 298.257223563
    e2 = 2 * f - f * f
    e_prime2 = e2 / (1 - e2)
    k0 = 0.9996
    lon0 = math.radians(99.0)

    phi = math.radians(lat)
    lam = math.radians(lon)

    N = a / math.sqrt(1 - e2 * math.sin(phi) ** 2)
    T = math.tan(phi) ** 2
    C = e_prime2 * math.cos(phi) ** 2
    A = math.cos(phi) * (lam - lon0)

    M = a * (
        (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256) * phi
        - (3 * e2 / 8 + 3 * e2**2 / 32 + 45 * e2**3 / 1024) * math.sin(2 * phi)
        + (15 * e2**2 / 256 + 45 * e2**3 / 1024) * math.sin(4 * phi)
        - (35 * e2**3 / 3072) * math.sin(6 * phi)
    )

    easting = 500000.0 + k0 * N * (
        A
        + (1 - T + C) * A**3 / 6
        + (5 - 18 * T + T**2 + 72 * C - 58 * e_prime2) * A**5 / 120
    )
    northing = k0 * (
        M
        + N * math.tan(phi) * (
            A**2 / 2
            + (5 - T + 9 * C + 4 * C**2) * A**4 / 24
            + (61 - 58 * T + T**2 + 600 * C - 330 * e_prime2) * A**6 / 720
        )
    )
    return easting, northing


def utm47n_to_dol_sheet(easting: float, northing: float) -> tuple[str, str]:
    """Convert UTM 47N meters to Thai DOL UTMMAP3 (2km) and UTMMAP4 (500m) sheet codes."""
    e_2k = int((easting % 100000) // 2000) * 2
    n_2k = int((northing % 100000) // 2000) * 2
    utmmap3 = f"{e_2k:02d}{n_2k:02d}"

    col = int((easting % 2000) // 500)
    row_from_bottom = int((northing % 2000) // 500)
    row_from_top = 3 - row_from_bottom
    utmmap4 = f"{row_from_top * 4 + col + 1:02d}"
    return utmmap3, utmmap4


def scrape_treasury_land_price() -> pd.DataFrame:
    scraped_at = datetime.now(BKK).isoformat(timespec="seconds")
    land_csv = CACHE_LAND_CSV if CACHE_LAND_CSV.exists() else (OUTPUT_DIR / "_land_10_bangkok.csv")
    if not land_csv.exists():
        download_treasury_bangkok_csv(land_csv)

    df_land = pd.read_csv(
        land_csv,
        usecols=["UTMMAP3", "UTMMAP4", "EVAPRICE"],
        dtype={"UTMMAP3": str, "UTMMAP4": str},
    )
    df_land["EVAPRICE"] = pd.to_numeric(df_land["EVAPRICE"], errors="coerce")
    df_land = df_land.dropna(subset=["EVAPRICE"])
    df_land = df_land[df_land["EVAPRICE"] > 0]
    df_land["utmmap3"] = df_land["UTMMAP3"].str.strip().str.zfill(4)
    df_land["utmmap4"] = df_land["UTMMAP4"].str.strip().str.zfill(2)

    agg_500m = (
        df_land.groupby(["utmmap3", "utmmap4"])["EVAPRICE"]
        .agg(
            parcel_count_500m="count",
            land_price_median_500m="median",
            land_price_mean_500m="mean",
            land_price_min_500m="min",
            land_price_max_500m="max",
        )
        .reset_index()
    )
    agg_2km = (
        df_land.groupby("utmmap3")["EVAPRICE"]
        .agg(
            parcel_count_2km="count",
            land_price_median_2km="median",
            land_price_mean_2km="mean",
            land_price_min_2km="min",
            land_price_max_2km="max",
        )
        .reset_index()
    )

    df_cam = pd.read_csv(CCTV_CSV, encoding="utf-8-sig")
    utm_rows = []
    for _, r in df_cam.iterrows():
        e, n = latlon_to_utm47n(float(r["latitude"]), float(r["longitude"]))
        m3, m4 = utm47n_to_dol_sheet(e, n)
        utm_rows.append({
            "camera_id": int(r["camera_id"]),
            "utm_easting": round(e, 2),
            "utm_northing": round(n, 2),
            "utmmap3": m3,
            "utmmap4": m4,
        })

    df_out = (
        pd.DataFrame(utm_rows)
        .merge(agg_500m, on=["utmmap3", "utmmap4"], how="left")
        .merge(agg_2km, on="utmmap3", how="left")
    )
    df_out["land_price_thb_per_sqwah"] = df_out.apply(
        lambda x: x["land_price_median_500m"]
        if pd.notna(x["parcel_count_500m"]) and x["parcel_count_500m"] >= 5
        else x["land_price_median_2km"],
        axis=1,
    )
    df_out["land_price_resolution"] = df_out.apply(
        lambda x: "500m_grid"
        if pd.notna(x["parcel_count_500m"]) and x["parcel_count_500m"] >= 5
        else "2km_grid_fallback",
        axis=1,
    )
    for col in [
        "land_price_median_500m", "land_price_mean_500m", "land_price_min_500m", "land_price_max_500m",
        "land_price_median_2km", "land_price_mean_2km", "land_price_min_2km", "land_price_max_2km",
        "land_price_thb_per_sqwah",
    ]:
        df_out[col] = df_out[col].round(2)

    df_out["scraped_at"] = scraped_at
    return df_out[FIELDNAMES]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = scrape_treasury_land_price()
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"Saved {len(df)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
