"""
Scraper for Web 2 -> saves raw CSV to raw_data/web2/web2_dopa_population.csv
Source: Department of Provincial Administration (DOPA / กรมการปกครอง) REST API
URL: https://stat.bora.dopa.go.th/stat/statnew/statMenu/newStat/stat/

Fetches August 2026 (BE 2569, yymm=6908) Bangkok population across all 50 districts
and 180 subdistricts to match the exact month of the Bangkok CCTV dataset.

วิธีรัน:
    python scrapers/dopa_population_scrape.py
"""

import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

BKK = ZoneInfo("Asia/Bangkok")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "raw_data" / "web2"
OUTPUT_PATH = OUTPUT_DIR / "web2_dopa_population.csv"

BASE_URL = "https://stat.bora.dopa.go.th/stat/statnew/connectSAPI/stat_forward.php"
YYMM = "6908"  # August 2569 BE = August 2026 CE
HEADERS = {"User-Agent": "Mozilla/5.0 (DSDE-CEDT-2110403 CarbonHotspotProject)"}

FIELDNAMES = [
    "rcode", "district_th", "subdistrict_code", "subdistrict_th", "yymm_be",
    "subdistrict_pop_male", "subdistrict_pop_female", "subdistrict_pop_total",
    "district_pop_total", "scraped_at",
]


def fetch_subdistricts(rcode: str) -> list[dict]:
    inner_api = (
        f"/api/statpophouse/v1/statpop/list?"
        f"action=44&yymmBegin={YYMM}&yymmEnd={YYMM}"
        f"&statType=0&statSubType=999&subType=99&cc=10&rcode={rcode}"
    )
    resp = requests.get(f"{BASE_URL}?API={inner_api}", headers=HEADERS, timeout=20, verify=False)
    resp.raise_for_status()
    return resp.json()


def scrape_dopa_population() -> pd.DataFrame:
    scraped_at = datetime.now(BKK).isoformat(timespec="seconds")
    rows = []

    for code_num in range(1001, 1051):
        rcode = str(code_num)
        data = fetch_subdistricts(rcode)
        for item in data:
            sub_name = str(item.get("lsttDesc", "")).replace("แขวง", "").strip()
            if not sub_name:
                continue
            dist_name = (
                str(item.get("lsrcodeDesc", ""))
                .replace("ท้องถิ่นเขต", "")
                .replace("เขต", "")
                .strip()
            )
            rows.append({
                "rcode": rcode,
                "district_th": dist_name,
                "subdistrict_code": int(item.get("lstt", 0)),
                "subdistrict_th": sub_name,
                "yymm_be": item.get("lsyymm", YYMM),
                "subdistrict_pop_male": int(item.get("lssumtotMale", 0)),
                "subdistrict_pop_female": int(item.get("lssumtotFemale", 0)),
                "subdistrict_pop_total": int(item.get("lssumtotTot", 0)),
            })
        time.sleep(0.1)

    df = pd.DataFrame(rows)
    dist_totals = df.groupby("rcode")["subdistrict_pop_total"].transform("sum")
    df["district_pop_total"] = dist_totals
    df["scraped_at"] = scraped_at
    return df[FIELDNAMES]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = scrape_dopa_population()
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"Saved {len(df)} subdistricts ({df['rcode'].nunique()} districts) to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
