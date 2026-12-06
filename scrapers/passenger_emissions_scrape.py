"""
Scrape average CO2 emissions by vehicle type from a static web page
using requests + BeautifulSoup.

Source :
    https://en.wikipedia.org/wiki/Environmental_impact_of_transport

Table scraped:
  Passenger transport in Europe: "Transport means | Passengers average |
  Emissions (g CO2/(km*pax))"

Output:
  raw_data/passenger_emissions.csv  - one row per vehicle/occupancy, incl. g CO2 per vehicle-km

Run from the repo root:
    python scrapers/passenger_emissions_scrape.py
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "raw_data" / "passenger_emissions.csv"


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
    soup = BeautifulSoup(html, "lxml")

    passenger = parse_passenger_table(soup, scraped_at)
    write_csv(OUTPUT_PATH, passenger)

    print(f"Scraped {URL}")
    print(f"\nPassenger ({len(passenger)} rows) -> {OUTPUT_PATH}")
    for r in passenger:
        print(f"  {r['vehicle_type']:<10} pax={r['avg_passengers']:<5} "
              f"{r['g_co2_per_passenger_km']:>6} g/pkm  -> {r['g_co2_per_vehicle_km']:>7} g/vehicle-km")


if __name__ == "__main__":
    main()