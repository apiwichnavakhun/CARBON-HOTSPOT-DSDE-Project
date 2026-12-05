"""
Scraper Template for Web 2 -> saves raw CSV to raw_data/web2/
รูปแบบตัวอย่าง: ดึงข้อมูลจาก API / JSON Endpoint (requests)
(ถ้าเว็บที่ 2 เป็น HTML ธรรมดา สามารถใช้ pattern BeautifulSoup เหมือน scrape_web1.py ได้เลย)

ติดตั้ง Library (ครั้งเดียว):
    pip install requests

วิธีรัน:
    python scrapers/scrape_web2.py
"""

import csv
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

# ==========================================
# Config (***Fix Here***)
# ==========================================
BKK = ZoneInfo("Asia/Bangkok")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "raw_data" / "web2"

# ***Fix Here***: ใส่ API URL ของเว็บที่ 2
API_URL = "https://api.example.com/v1/items"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json",
}

# ***Fix Here***: ชื่อคอลัมน์ต้องตรงกับ web2_bronze_schema ใน Notebook
# (ไม่ต้องใส่ source_file_hash และ ingested_at เพราะ Notebook จะเติมให้ตอน Ingest)
FIELDNAMES = ["record_id", "raw_name", "raw_metric", "raw_timestamp"]


def scrape_web2() -> list[dict[str, str]]:
    """ดึงข้อมูลจาก API ของเว็บที่ 2 แล้วคืนค่าเป็น list ของ dict"""
    rows: list[dict[str, str]] = []
    scraped_at = datetime.now(BKK).isoformat(timespec="seconds")

    # ***Fix Here***: ปรับ query params / pagination ตาม API จริง
    for page in range(1, 2):
        resp = requests.get(
            API_URL,
            params={"page": page, "limit": 50},
            headers=HEADERS,
            timeout=15,
        )
        resp.raise_for_status()
        payload = resp.json()

        # ***Fix Here***: ปรับ key ให้ตรงกับโครงสร้าง JSON ที่ API ส่งกลับมา
        items = payload.get("data", [])
        for idx, item in enumerate(items, start=1):
            rows.append({
                "record_id": str(item.get("id", f"W2-P{page}-{idx:03d}")),
                "raw_name": str(item.get("name", "")),
                "raw_metric": str(item.get("score", "")),
                "raw_timestamp": str(item.get("updated_at", scraped_at)),
            })

        time.sleep(0.5)

    return rows


def save_raw_csv(rows: list[dict[str, str]]) -> Path:
    """บันทึกข้อมูลดิบเป็น CSV ลงใน raw_data/web2/"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now(BKK).strftime("%Y-%m-%d")
    output_path = OUTPUT_DIR / f"web2_{date_str}.csv"

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    return output_path


def main() -> None:
    print("Scraping Web 2...")
    rows = scrape_web2()
    output_path = save_raw_csv(rows)
    print(f"Saved {len(rows)} rows -> {output_path}")


if __name__ == "__main__":
    main()
