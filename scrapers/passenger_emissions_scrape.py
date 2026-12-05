"""
Scrape average CO2 emissions by vehicle type from a static web page
using requests + BeautifulSoup.

Source :
    https://en.wikipedia.org/wiki/Environmental_impact_of_transport

Tables scraped:
  1. Passenger transport in Europe: "Transport means | Passengers average |
     Emissions (g CO2/(km*pax))"
  2. Freight: "Mode of Transport | kg of CO2 per Ton-Mile"

Outputs (in scrapping/data/):
  raw/environmental_impact_of_transport.html  - snapshot of the page that was parsed
  passenger_emissions.csv  - one row per vehicle/occupancy, incl. g CO2 per vehicle-km
  freight_emissions.csv    - one row per mode, incl. g CO2 per tonne-km

"""

from __future__ import annotations

import csv
import re
from datetime import datetime, timezone
from pathlib import Path

import requests
from bs4 import BeautifulSoup, Tag

URL = "https://en.wikipedia.org/wiki/Environmental_impact_of_transport"
HEADERS = {"User-Agent": "DataSciStudentProject/1.0 (educational web scraping; python-requests)"}

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"

KM_PER_MILE = 1.609344
TONNE_PER_SHORT_TON = 0.90718474  # US "ton-mile" uses short tons


# ---------- fetching ----------

def fetch_html(url: str) -> str:
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return resp.text


# ---------- parsing helpers ----------

def clean_text(cell: Tag) -> str:
    """Cell text without footnote markers like [14] and with normalised spaces."""
    for sup in cell.find_all("sup"):
        sup.decompose()
    text = cell.get_text(" ", strip=True)
    text = re.sub(r"\[\d+\]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def to_number(text: str) -> float | None:
    m = re.search(r"-?\d+(?:[.,]\d+)?", text)
    return float(m.group().replace(",", ".")) if m else None


def table_rows(table: Tag) -> list[list[str]]:
    return [
        [clean_text(c) for c in tr.find_all(["th", "td"])]
        for tr in table.find_all("tr")
    ]


def find_table(soup: BeautifulSoup, header_keyword: str) -> Tag:
    """Return the first wikitable whose header row contains header_keyword.

    Whitespace is ignored when matching, because e.g. CO<sub>2</sub> renders as "CO 2".
    """
    def squash(s: str) -> str:
        return re.sub(r"\s+", "", s).lower()

    for table in soup.select("table.wikitable"):
        first_row = table.find("tr")
        header = "".join(th.get_text("", strip=True) for th in first_row.find_all("th"))
        if squash(header_keyword) in squash(header):
            return table
    raise ValueError(f"No table with header containing {header_keyword!r} — page layout may have changed")


def source_note(table: Tag) -> str:
    """Text of the paragraph just above the table (describes what the table is)."""
    prev = table.find_previous("p")
    return clean_text(prev) if prev else ""


# ---------- table-specific parsers ----------

def parse_passenger_table(soup: BeautifulSoup, scraped_at: str) -> list[dict]:
    table = find_table(soup, "g CO2")
    note = source_note(table)
    rows = table_rows(table)[1:]  # skip header
    out = []
    for vehicle, pax, g_per_pkm in (r[:3] for r in rows if len(r) >= 3):
        pax_n, g_pkm_n = to_number(pax), to_number(g_per_pkm)
        out.append({
            "vehicle_type": vehicle,
            "avg_passengers": pax_n,
            "g_co2_per_passenger_km": g_pkm_n,
            # per-vehicle factor = per-passenger factor x occupancy
            "g_co2_per_vehicle_km": round(pax_n * g_pkm_n, 1) if pax_n and g_pkm_n else None,
            "region": "Europe",
            "table_note": note,
            "source_url": URL,
            "scraped_at": scraped_at,
        })
    return out


def parse_freight_table(soup: BeautifulSoup, scraped_at: str) -> list[dict]:
    table = find_table(soup, "Ton-Mile")
    note = source_note(table)
    rows = table_rows(table)[1:]
    out = []
    for mode, kg_per_tm in (r[:2] for r in rows if len(r) >= 2):
        kg = to_number(kg_per_tm)
        out.append({
            "mode": mode,
            "kg_co2_per_ton_mile": kg,
            "g_co2_per_tonne_km": round(kg * 1000 / (KM_PER_MILE * TONNE_PER_SHORT_TON), 1) if kg else None,
            "table_note": note,
            "source_url": URL,
            "scraped_at": scraped_at,
        })
    return out


# ---------- output ----------

def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig opens cleanly in Excel
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    scraped_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    html = fetch_html(URL)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    (RAW_DIR / "environmental_impact_of_transport.html").write_text(html, encoding="utf-8")

    soup = BeautifulSoup(html, "lxml")

    passenger = parse_passenger_table(soup, scraped_at)
    freight = parse_freight_table(soup, scraped_at)

    write_csv(DATA_DIR / "passenger_emissions.csv", passenger)
    write_csv(DATA_DIR / "freight_emissions.csv", freight)

    print(f"Scraped {URL}")
    print(f"\nPassenger ({len(passenger)} rows) -> data/passenger_emissions.csv")
    for r in passenger:
        print(f"  {r['vehicle_type']:<10} pax={r['avg_passengers']:<5} "
              f"{r['g_co2_per_passenger_km']:>6} g/pkm  -> {r['g_co2_per_vehicle_km']:>7} g/vehicle-km")
    print(f"\nFreight ({len(freight)} rows) -> data/freight_emissions.csv")
    for r in freight:
        print(f"  {r['mode']:<12} {r['kg_co2_per_ton_mile']:>7} kg/ton-mile -> {r['g_co2_per_tonne_km']:>6} g/tonne-km")


if __name__ == "__main__":
    main()