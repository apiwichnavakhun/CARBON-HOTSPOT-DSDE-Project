# Bangkok Traffic Carbon Hotspot Analysis (DSDE Project)

An end-to-end Data Science & Data Engineering project analyzing traffic-related CO2 emission hotspots across Bangkok using CCTV vehicle detections, official appraised land prices, Bangkok district/subdistrict population statistics, and vehicle emission factors — built on a **DuckLake Medallion Architecture (Bronze → Silver → Gold)** with an interactive **Streamlit** dashboard.

🌐 **Live dashboard: [https://carbonhotspot.streamlit.app/](https://carbonhotspot.streamlit.app/)**

📄 **Project report (problem, method, results): [REPORT.md](REPORT.md)**

---

## Project Structure

```text
CARBON-HOTSPOT-DSDE-Project/
├── count_vehicle/                  # Upstream camera sampling & YOLO vehicle-counting reference scripts
│   ├── 01_create_template.py
│   ├── 02_camera_sampling.py
│   ├── 03_image_quality_check.py
│   ├── 04_count_vehicle.py
│   └── README.md
├── scrapers/                       # Web scrapers & API collectors -> raw_data/
│   ├── treasury_land_price_scrape.py
│   ├── dopa_population_scrape.py
│   ├── camera_location_area_scrape.py
│   ├── passenger_emissions_scrape.py
│   └── thai_vehicle_emissions_scrape.py
├── raw_data/                       # Raw CSV datasets (inputs to Bronze layer)
│   ├── vehicle_counts.csv          # 13,365 CCTV frame observations across 22 cameras
│   ├── cctv_info.csv               # Camera metadata & English/Thai location names
│   ├── web1_land_price.csv         # Treasury Dept. appraised land prices (THB/sq.wah)
│   ├── web2_dopa_population.csv    # DOPA Bangkok population (50 districts, 180 subdistricts)
│   ├── web3_camera_location_area.csv  # OSM reverse-geocoded locations + Wikipedia district areas
│   ├── passenger_emissions.csv     # Wikipedia European passenger CO2 emission factors
│   └── thai_vehicle_emissions.csv  # Chulalongkorn Univ. Thai driving-cycle CO2 emission factors
├── data/
│   └── gold/
│       └── bangkok_districts.geojson  # Bangkok 50-district boundary polygons for map visualization
├── exports/                        # Exported Gold CSV tables consumed by the dashboard
│   ├── gold_camera_carbon_summary.csv
│   ├── gold_hourly_carbon_summary.csv
│   └── gold_district_population_summary.csv
├── dashboard/                      # Interactive Streamlit dashboard
│   ├── .streamlit/config.toml
│   └── app.py
├── lakehouse_pipeline.ipynb        # DuckLake Bronze -> Silver -> Gold pipeline notebook
├── requirements.txt
├── REPORT.md                       # Project report: problem, method, results
└── README.md
```

---

## Medallion Architecture (`lakehouse_pipeline.ipynb`)

| Layer | Tables | Description |
| :--- | :--- | :--- |
| **Bronze** | `vehicle_counts_raw`, `web1_land_price_raw`, `web2_population_raw`, `web3_location_area_raw`, `passenger_emissions_raw`, `thai_vehicle_emissions_raw` | Raw string-typed ingestion from `raw_data/` with file hashes and ingestion timestamps |
| **Silver** | `vehicle_counts_clean`, `web1_land_price_clean`, `web2_population_clean`, `web3_location_area_clean`, `vehicle_emission_factors` | Cleaned, typed, deduplicated tables enforcing Data Contracts and unified vehicle class emission factors (`0`=car, `1`=motorcycle, `2`=bus, `3`=truck) |
| **Gold** | `camera_carbon_summary` (22 rows)<br>`hourly_carbon_summary` (350 rows)<br>`district_population_summary` (50 rows) | Analytics-ready summary tables joining traffic, CO2 proxy, land valuation, and population density; exported to `exports/` |

> `project_lakehouse/` (DuckLake metadata + Parquet files) is excluded via `.gitignore` because DuckLake stores machine-specific absolute paths. Running `lakehouse_pipeline.ipynb` recreates it automatically.

---

## Getting Started

### 1. Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### 2. (Optional) Re-run Scrapers

All scraped raw CSVs are already included in `raw_data/`. To refresh them from their upstream APIs/web sources, run from the repository root:

```powershell
python scrapers/treasury_land_price_scrape.py
python scrapers/dopa_population_scrape.py
python scrapers/camera_location_area_scrape.py
python scrapers/passenger_emissions_scrape.py
python scrapers/thai_vehicle_emissions_scrape.py
```

### 3. Build Lakehouse & Export Gold Tables

Open `lakehouse_pipeline.ipynb` in Jupyter / VS Code and run all cells (`Run All`). This builds `project_lakehouse/` (Bronze → Silver → Gold) and exports the three Gold CSVs into `exports/`.

### 4. Run the Streamlit Dashboard

The deployed version is live at [https://carbonhotspot.streamlit.app/](https://carbonhotspot.streamlit.app/) (Streamlit Community Cloud, auto-redeploys from `main`). To run it locally:

```powershell
cd dashboard
python -m streamlit run app.py
```

The dashboard loads its Gold tables from `exports/`, district boundaries from `data/gold/bangkok_districts.geojson`, and frame-level metadata from `raw_data/`. Its theme configuration is in `dashboard/.streamlit/config.toml`.
