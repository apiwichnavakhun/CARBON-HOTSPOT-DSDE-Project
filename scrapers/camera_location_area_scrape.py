"""
Scraper for Web 3 -> saves raw CSV to raw_data/web3/web3_camera_location_area.csv
Sources:
  1. OpenStreetMap Nominatim Reverse Geocoding API (lat, lon -> road, subdistrict, district, postcode)
  2. Wikipedia (EN & TH) Bangkok 50 Districts tables (requests + BeautifulSoup -> district_en, area_km2)

วิธีรัน:
    python scrapers/camera_location_area_scrape.py
"""

import json
import re
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from bs4 import BeautifulSoup

BKK = ZoneInfo("Asia/Bangkok")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CCTV_CSV = PROJECT_ROOT / "raw_data" / "cctv_info.csv"
OUTPUT_DIR = PROJECT_ROOT / "raw_data" / "web3"
OUTPUT_PATH = OUTPUT_DIR / "web3_camera_location_area.csv"
CACHE_JSON = OUTPUT_DIR / "_nominatim_cache.json"

EN_WIKI_URL = "https://en.wikipedia.org/wiki/List_of_districts_of_Bangkok"
TH_WIKI_URL = "https://th.wikipedia.org/wiki/%E0%B8%A3%E0%B8%B2%E0%B8%A2%E0%B8%8A%E0%B8%B7%E0%B9%88%E0%B8%AD%E0%B9%80%E0%B8%82%E0%B8%95%E0%B8%82%E0%B8%AD%E0%B8%87%E0%B8%81%E0%B8%A3%E0%B8%B8%E0%B8%87%E0%B9%80%E0%B8%97%E0%B8%9E%E0%B8%A1%E0%B8%AB%E0%B8%B2%E0%B8%99%E0%B8%84%E0%B8%A3"
HEADERS = {"User-Agent": "DSDE_CEDT_2110403_CarbonHotspotProject/1.0"}

FIELDNAMES = [
    "camera_id", "latitude", "longitude", "osm_road", "subdistrict_th",
    "district_th", "district_en", "postcode", "district_area_km2", "scraped_at",
]


def clean_text(text: str) -> str:
    text = re.sub(r"\[[^\]]*\]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def clean_thai_admin(name: str) -> str:
    if not name:
        return ""
    for prefix in ["แขวง", "เขต", "ตำบล", "อำเภอ"]:
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name.replace("ราษฏร์บูรณะ", "ราษฎร์บูรณะ").strip()


def parse_number(text: str) -> float | None:
    m = re.search(r"([\d,]+\.?\d*)", text)
    return float(m.group(1).replace(",", "")) if m else None


def scrape_wiki_districts_area() -> pd.DataFrame:
    resp_en = requests.get(EN_WIKI_URL, headers=HEADERS, timeout=20)
    resp_en.raise_for_status()
    soup_en = BeautifulSoup(resp_en.text, "lxml")
    tbl_en = next(t for t in soup_en.find_all("table", class_="wikitable") if len(t.find_all("tr")) >= 50)

    en_rows = []
    for tr in tbl_en.find_all("tr")[1:]:
        cells = [clean_text(td.get_text(" ", strip=True)) for td in tr.find_all(["td", "th"])]
        if len(cells) < 6:
            continue
        d_th = clean_thai_admin(cells[3])
        if not re.search(r"[\u0E00-\u0E7F]", d_th) or d_th == "รวม":
            continue
        en_rows.append({"district_th": d_th, "district_en": cells[0]})
    df_en = pd.DataFrame(en_rows).drop_duplicates(subset=["district_th"])

    resp_th = requests.get(TH_WIKI_URL, headers=HEADERS, timeout=20)
    resp_th.raise_for_status()
    soup_th = BeautifulSoup(resp_th.text, "lxml")
    tables = soup_th.find_all("table", class_="wikitable")

    def extract_year_col(table, target_year: str) -> dict[str, float]:
        trs = table.find_all("tr")
        header_row = [clean_text(c.get_text(" ", strip=True)) for c in trs[1].find_all(["th", "td"])]
        yr_idx = next((i for i, h in enumerate(header_row) if target_year in h), None)
        if yr_idx is None:
            return {}
        out = {}
        for tr in trs[2:]:
            cells = [clean_text(c.get_text(" ", strip=True)) for c in tr.find_all(["td", "th"])]
            if len(cells) <= yr_idx:
                continue
            d_th = clean_thai_admin(cells[1])
            val = parse_number(cells[yr_idx])
            if d_th and d_th != "รวม" and val and val > 0 and re.search(r"[\u0E00-\u0E7F]", d_th):
                out[d_th] = val
        return out

    pop_2565 = extract_year_col(tables[1], "2565")
    den_2565 = extract_year_col(tables[2], "2565")
    area_rows = [
        {"district_th": d, "district_area_km2": round(pop / den_2565[d], 3)}
        for d, pop in pop_2565.items()
        if den_2565.get(d)
    ]
    df_area = pd.DataFrame(area_rows)
    return df_en.merge(df_area, on="district_th", how="outer")


def reverse_geocode(lat: float, lon: float) -> dict:
    resp = requests.get(
        "https://nominatim.openstreetmap.org/reverse",
        params={
            "lat": lat,
            "lon": lon,
            "format": "jsonv2",
            "accept-language": "th",
            "addressdetails": 1,
            "zoom": 18,
        },
        headers=HEADERS,
        timeout=20,
    )
    resp.raise_for_status()
    return resp.json()


def scrape_camera_location_area() -> pd.DataFrame:
    scraped_at = datetime.now(BKK).isoformat(timespec="seconds")
    df_cam = pd.read_csv(CCTV_CSV, encoding="utf-8-sig")
    df_wiki = scrape_wiki_districts_area()

    cache = {}
    if CACHE_JSON.exists():
        cache = json.loads(CACHE_JSON.read_text(encoding="utf-8"))

    records = []
    for _, row in df_cam.iterrows():
        cid = str(row["camera_id"])
        lat, lon = float(row["latitude"]), float(row["longitude"])
        if cid in cache:
            data = cache[cid]
        else:
            data = reverse_geocode(lat, lon)
            cache[cid] = data
            time.sleep(1.05)

        addr = data.get("address", {})
        raw_vals = [
            addr.get("quarter", ""),
            addr.get("suburb", ""),
            addr.get("city_district", ""),
            addr.get("county", ""),
            addr.get("neighbourhood", ""),
        ]
        district_th, subdistrict_th = "", ""
        for v in raw_vals:
            if not v:
                continue
            if v.startswith("เขต") and not district_th:
                district_th = clean_thai_admin(v)
            elif v.startswith("แขวง") and not subdistrict_th:
                subdistrict_th = clean_thai_admin(v)

        if not district_th:
            district_th = clean_thai_admin(addr.get("suburb") or addr.get("city_district") or "")
        if not subdistrict_th:
            subdistrict_th = clean_thai_admin(addr.get("quarter") or addr.get("neighbourhood") or "")

        records.append({
            "camera_id": int(row["camera_id"]),
            "latitude": lat,
            "longitude": lon,
            "osm_road": addr.get("road", ""),
            "subdistrict_th": subdistrict_th,
            "district_th": district_th,
            "postcode": addr.get("postcode", ""),
        })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_JSON.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")

    df_out = pd.DataFrame(records).merge(df_wiki, on="district_th", how="left")
    df_out["scraped_at"] = scraped_at
    return df_out[FIELDNAMES]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = scrape_camera_location_area()
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"Saved {len(df)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
