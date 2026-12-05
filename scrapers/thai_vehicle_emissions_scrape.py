"""
Scrape Thai on-road CO2 emission factors (g/km per vehicle) from a static web page
using requests + BeautifulSoup.

Source (Chulalongkorn University thesis, 2016 — abstract page, static HTML):
    https://digital.car.chula.ac.th/chulaetd/16886
    "การพัฒนาตัวคูณมลพิษเพื่อประเมินการปลดปล่อยก๊าซคาร์บอนไดออกไซด์และมีเทน"
    Vehicles were tested on a chassis dynamometer using a Bangkok driving cycle.

The abstract reports EF-CO2 as a range (g/km) for 4 vehicle types:
    HDDV = รถยนต์ดีเซลใหญ่ (heavy-duty diesel, e.g. trucks)
    LDDV = รถยนต์ดีเซลเล็ก (light-duty diesel, e.g. pickups)
    LDGV = รถยนต์เบนซิน    (light-duty gasoline, e.g. cars/taxis)
    MC   = รถจักรยานยนต์   (motorcycles)

Output (raw strings, cleaned later in the Silver layer):
    raw_data/thai_vehicle_emissions.csv

Run from the repo root:
    python scrapers/thai_vehicle_emissions_scrape.py
"""

from __future__ import annotations

import csv
import re
from datetime import datetime, timezone
from pathlib import Path

import requests
from bs4 import BeautifulSoup

URL = "https://digital.car.chula.ac.th/chulaetd/16886"
HEADERS = {"User-Agent": "DataSciStudentProject/1.0 (educational web scraping; python-requests)"}

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "raw_data" / "thai_vehicle_emissions.csv"

FIELDNAMES = [
    "vehicle_type",            # HDDV / LDDV / LDGV / MC
    "vehicle_type_th",         # Thai name from the abstract
    "g_co2_per_vehicle_km_min",
    "g_co2_per_vehicle_km_max",
    "test_cycle",
    "study_year",
    "source_url",
    "scraped_at",
]


def fetch_html(url: str) -> str:
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return resp.text


def parse_abstract(soup: BeautifulSoup) -> str:
    abstract = soup.select_one("div#abstract")
    if abstract is None:
        raise ValueError("Abstract block (div#abstract) not found — page layout may have changed")
    return re.sub(r"\s+", " ", abstract.get_text(" ", strip=True))


def parse_thai_names(text: str) -> dict[str, str]:
    """Map vehicle code -> Thai name, e.g. 'HDDV' -> 'รถยนต์ดีเซลใหญ่' (first mention wins)."""
    names: dict[str, str] = {}
    for th_name, code in re.findall(r"(รถ\S*?)\s*\(([A-Z]{2,5})\)", text):
        names.setdefault(code, th_name)
    return names


def parse_co2_ranges(text: str) -> list[tuple[str, str, str]]:
    """
    Find the sentence
        '... HDDV มีค่า EF-CO2 สูงสุด รองลงมาคือ LDDV, LDGV และ MC
         โดยพบค่าเฉลี่ย EF-CO2 อยู่ในช่วงเท่ากับ 1,080.3-1,280.9, 231.9-338.1, ... กรัมต่อกิโลเมตร'
    and pair each vehicle code with its (min, max) range, in the order they are listed.
    """
    m = re.search(r"พบว่า\s*(.*?)โดยพบค่าเฉลี่ย\s*EF-CO2\s*อยู่ในช่วงเท่ากับ\s*(.*?)กรัมต่อกิโลเมตร", text)
    if m is None:
        raise ValueError("EF-CO2 sentence not found in abstract — page text may have changed")
    codes = re.findall(r"\b([A-Z]{2,5})\b", m.group(1).replace("EF-CO2", ""))
    ranges = re.findall(r"([\d,]+(?:\.\d+)?)\s*-\s*([\d,]+(?:\.\d+)?)", m.group(2))
    if len(codes) != len(ranges):
        raise ValueError(f"Mismatch: {len(codes)} vehicle codes {codes} vs {len(ranges)} ranges {ranges}")
    return [(code, lo, hi) for code, (lo, hi) in zip(codes, ranges)]


def parse_study_year(soup: BeautifulSoup) -> str:
    meta = soup.find("meta", attrs={"name": "bepress_citation_date"})
    return meta["content"].strip() if meta and meta.get("content") else ""


def main() -> None:
    scraped_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    soup = BeautifulSoup(fetch_html(URL), "lxml")

    text = parse_abstract(soup)
    names = parse_thai_names(text)
    study_year = parse_study_year(soup)

    rows = [
        {
            "vehicle_type": code,
            "vehicle_type_th": names.get(code, ""),
            "g_co2_per_vehicle_km_min": lo,   # kept as raw text, e.g. "1,080.3"
            "g_co2_per_vehicle_km_max": hi,
            "test_cycle": "Bangkok driving cycle (chassis dynamometer)",
            "study_year": study_year,
            "source_url": URL,
            "scraped_at": scraped_at,
        }
        for code, lo, hi in parse_co2_ranges(text)
    ]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Scraped {URL}")
    print(f"Saved {len(rows)} rows -> {OUTPUT_PATH.relative_to(PROJECT_ROOT)}")
    for r in rows:
        print(f"  {r['vehicle_type']:<5} {r['vehicle_type_th']:<18} "
              f"{r['g_co2_per_vehicle_km_min']:>8} - {r['g_co2_per_vehicle_km_max']:<8} g/km")


if __name__ == "__main__":
    main()
