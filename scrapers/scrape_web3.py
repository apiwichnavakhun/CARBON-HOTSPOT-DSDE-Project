"""
Scraper Template for Web 3 -> saves raw CSV to raw_data/web3/
รูปแบบตัวอย่าง: ดึงข้อมูลจากหน้าเว็บ HTML (requests + BeautifulSoup)

ติดตั้ง Library (ครั้งเดียว):
    pip install requests beautifulsoup4

วิธีรัน:
    python scrapers/scrape_web3.py
"""

import csv
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
from bs4 import BeautifulSoup

# ==========================================
# Config (***Fix Here***)
# ==========================================
BKK = ZoneInfo("Asia/Bangkok")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "raw_data" / "web3"

# ***Fix Here***: ใส่ URL ของเว็บที่ 3
BASE_URL = "https://example.org/catalog"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}

# ***Fix Here***: ชื่อคอลัมน์ต้องตรงกับ web3_bronze_schema ใน Notebook
# (ไม่ต้องใส่ source_file_hash และ ingested_at เพราะ Notebook จะเติมให้ตอน Ingest)
FIELDNAMES = ["record_id", "raw_name", "raw_category", "raw_timestamp"]


def scrape_web3() -> list[dict[str, str]]:
    """ดึงข้อมูลจากเว็บที่ 3 แล้วคืนค่าเป็น list ของ dict"""
    rows: list[dict[str, str]] = []
    scraped_at = datetime.now(BKK).isoformat(timespec="seconds")

    # ***Fix Here***: ปรับจำนวนหน้า (pagination) ตามโครงสร้างเว็บจริง
    for page in range(1, 2):
        url = f"{BASE_URL}?page={page}"
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()

        soup = BeautifulSoup(resp.text, "html.parser")

        # ***Fix Here***: เปลี่ยน CSS Selector ให้ตรงกับ HTML ของเว็บจริง
        cards = soup.select(".catalog-row")
        for idx, card in enumerate(cards, start=1):
            name_el = card.select_one(".title")
            category_el = card.select_one(".category")

            rows.append({
                "record_id": f"W3-P{page}-{idx:03d}",  # ***Fix Here***: ใช้ ID จริงจากเว็บถ้ามี
                "raw_name": name_el.get_text(strip=True) if name_el else "",
                "raw_category": category_el.get_text(strip=True) if category_el else "",
                "raw_timestamp": scraped_at,
            })

        time.sleep(1.0)

    return rows


def save_raw_csv(rows: list[dict[str, str]]) -> Path:
    """บันทึกข้อมูลดิบเป็น CSV ลงใน raw_data/web3/"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now(BKK).strftime("%Y-%m-%d")
    output_path = OUTPUT_DIR / f"web3_{date_str}.csv"

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    return output_path


def main() -> None:
    print("Scraping Web 3...")
    rows = scrape_web3()
    output_path = save_raw_csv(rows)
    print(f"Saved {len(rows)} rows -> {output_path}")


if __name__ == "__main__":
    main()
