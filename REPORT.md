# Project Report: Bangkok Traffic Carbon Hotspot

Course 2110403 Data Science and Data Engineering (DSDE)

**Live dashboard:** [https://carbonhotspot.streamlit.app/](https://carbonhotspot.streamlit.app/)

> Every number in this report is computed from the Gold tables in `exports/`, produced by running `lakehouse_pipeline.ipynb`.
> CCTV data covers 25–31 August 2026, 06:00–21:00.

---

## 1. Problem Statement

Bangkok has traffic CCTV cameras all over the city, but their images are not used to estimate **where traffic carbon emissions concentrate**.

This project asks:

1. **Where are the carbon hotspots**, and how do **Phra Nakhon (east bank)** and **Thonburi (west bank)** of the Chao Phraya River compare?
2. **Which vehicle types** emit CO2 out of proportion to their numbers?
3. **What time of day** do emissions peak?
4. Is traffic CO2 **related to land price and population density** in the surrounding area?

### Key metric: CO2 proxy

We do not measure CO2 in the air directly. Instead we build a **CO2 proxy (g/km per image)** from the vehicles visible in each image:

```
CO2 proxy = Σ (number of type-k vehicles in the image × CO2 emission factor of type k per km)
```

It means "if every vehicle in the image drove 1 km, how many grams of CO2 would they emit in total". A high value means dense traffic and/or many heavy vehicles at that spot.

---

## 2. Data Sources

| # | Source | How it was collected | Used for |
| :- | :--- | :--- | :--- |
| 0 | 22 Bangkok traffic CCTV cameras (13,365 images) | Camera sampling + YOLO vehicle counting (`count_vehicle/`) | Counts of 4 vehicle types per image |
| 1 | Treasury Department appraised land prices (2.28 M parcels) | data.go.th CKAN API | Land price around each camera (THB/sq.wah) |
| 2 | DOPA Bangkok population, Aug 2026 (50 districts, 180 subdistricts) | DOPA REST API | Population and population density |
| 3 | Camera locations + district areas | OSM Nominatim + Wikipedia | Road / subdistrict / district names and area (km²) |
| 4 | CO2 per passenger-km by transport mode | Wikipedia (Environmental impact of transport) | Emission factors for cars, motorcycles, buses |
| 5 | CO2 of heavy-duty diesel vehicles on a Bangkok driving cycle | Chulalongkorn University thesis (2016) | Emission factor for trucks |

---

## 3. Methodology

```
CCTV images ─► count_vehicle/ (sampling, QC, YOLO) ─► raw_data/vehicle_counts.csv ─┐
Web / API   ─► scrapers/ (5 scripts)               ─► raw_data/*.csv              ─┤
                                                                                    ▼
                    lakehouse_pipeline.ipynb  (DuckLake: Bronze ─► Silver ─► Gold)
                                                                                    ▼
                          exports/*.csv  ─►  dashboard/app.py (Streamlit)
```

### 3.1 Camera sampling and vehicle counting (`count_vehicle/`)

1. **Classify cameras** by road type and city side (Phra Nakhon / Thonburi) using OpenStreetMap Overpass.
2. **Spatially stratified sampling** on UTM 47N coordinates: 11 cameras per side, 22 in total, covering 12 districts.
3. **Filter bad frames** such as blank white, blank black, or frozen images.
4. **Count vehicles with YOLO** in 4 classes (car, motorcycle, bus, truck), with a time-adaptive confidence threshold (0.28 day / 0.20 night).

Result: 13,365 images, about 600 per camera, from 25–31 Aug 2026.

### 3.2 Web scraping (`scrapers/`)

- **Land price:** convert each camera's coordinates to Land Department UTM map sheets and take the median parcel price within the 500 m grid cell (falling back to the 2 km cell when it has fewer than 5 parcels).
- **Population:** fetched for the same month as the images (Aug 2026), all 50 districts.
- **Location:** reverse-geocode camera coordinates to road, subdistrict and district, and take district areas from Wikipedia.
- **Emission factors:** scrape the tables from Wikipedia and the Chulalongkorn thesis abstract.

### 3.3 Medallion lakehouse (`lakehouse_pipeline.ipynb`)

| Layer | What it does |
| :--- | :--- |
| **Bronze** | Stores raw data as strings, with file hash and ingestion time. Duplicate loads are prevented by an anti-join on the file hash / scrape run. |
| **Silver** | Enforces Data Contracts (schema + types), checks missing / invalid values before cleaning, casts types, deduplicates, and maps emission factors to the same vehicle codes as the counts (0 = car, 1 = motorcycle, 2 = bus, 3 = truck). |
| **Gold** | Joins everything into 3 analysis-ready tables: per camera (22 rows), per camera-hour (350 rows), per district (50 rows), exported to `exports/`. |

**Emission factors used (Silver `vehicle_emission_factors`)**

| Vehicle type | g CO2 / vehicle-km | Source |
| :--- | ---: | :--- |
| Car | 195 | Wikipedia: average of small/large car × average occupancy |
| Motorcycle | 87 | Wikipedia |
| Bus | 866 | Wikipedia |
| Truck | 1,179 | Chulalongkorn thesis: midpoint of the HDDV range on the Bangkok driving cycle |

### 3.4 Dashboard (`dashboard/app.py`)

Deployed on Streamlit Community Cloud: [https://carbonhotspot.streamlit.app/](https://carbonhotspot.streamlit.app/)

A Streamlit + Plotly + pydeck dashboard with 3 main parts:

- **Map:** choose to show CO2 proxy, land price, or population density, shaded by district with camera points.
- **Overview:** key-finding tiles, CO2 by hour of day for both sides, vehicle share vs CO2 share, and CO2 by land-price tier.
- **Hotspots and comparisons:** every camera ranked on each side, land price vs CO2, and distributions of CO2 / land price / population density for both sides.

Chart design principles: every chart title states the insight, computed live from the data for the selected time window; comparisons use position on a common scale; one color pair is used throughout (blue = Phra Nakhon, orange = Thonburi).

---

## 4. Results

### 4.1 Thonburi emits about 1.8× more CO2 than Phra Nakhon

| | Phra Nakhon | Thonburi |
| :--- | ---: | ---: |
| Cameras / images | 11 / 6,675 | 11 / 6,690 |
| Vehicles per image (mean) | 3.8 | 6.6 |
| CO2 proxy, mean (g/km per image) | 1,298 | **2,350** |
| CO2 proxy, median | 1,172 | **2,378** |
| Land price, median (THB/sq.wah) | 75,000 | 52,000 |
| Population density, median (people/km²) | 5,198 | 11,084 |

The typical (median) Thonburi camera emits about **2×** the typical Phra Nakhon camera.

### 4.2 The #1 hotspot is in Phra Nakhon, but Thonburi is higher at every other rank

- **Camera 277 (Ratchathewi, Ko Phaya Thai)** is the highest at **4,383 g/km**, averaging 13.4 vehicles per image.
- Ranks 2–5 are all in Thonburi (Thon Buri district: cameras 1103, 26, 36, 1195, between 2,946 and 3,361 g/km).
- Compared rank for rank (#2 vs #2, #3 vs #3, …), Thonburi is higher at **every rank except #1**.
- Phra Nakhon has a single standout hotspot; Thonburi is high across the board.

### 4.3 Trucks and buses are only 18% of vehicles but emit 56% of CO2

| Vehicle type | Share of vehicles | Share of CO2 |
| :--- | ---: | ---: |
| Car | 77.5% | 43.1% |
| Truck | 12.3% | **41.1%** |
| Bus | 6.0% | **14.8%** |
| Motorcycle | 4.3% | 1.1% |

One truck emits about **6×** as much as one car (1,179 vs 195 g/km), so reducing heavy vehicles cuts more CO2 than reducing the same share of small vehicles.

> The motorcycle share (4%) is likely below Bangkok's true share: motorcycles are small in low-resolution CCTV images, which makes them hard for YOLO to detect.

### 4.4 Time of day: Thonburi is higher almost all day

- Thonburi is higher than Phra Nakhon in every hour from 06:00 to 21:00, by about **1.8×** on average (median 1.9×).
- From **09:00 to 15:00** Thonburi is about **2×** higher in nearly every hour, peaking at 12:00 (3,030 g/km); the gap is narrowest in the evening.
- After 18:00 values drop sharply on both sides, partly because dark images lower the vehicle counts, so night-time values should not be over-interpreted.

### 4.5 The more expensive the land, the lower the CO2

- Correlation between land price and CO2 proxy: **r = −0.55** (n = 22, moderate).

| Land-price tier | Cameras | Mean CO2 proxy |
| :--- | ---: | ---: |
| Low (< 45k) | 4 | 2,675 |
| Medium (45k–80k) | 11 | 1,949 |
| High (80k–150k) | 5 | 1,332 |
| Prime CBD (≥ 150k) | 2 | 663 |

- The cheapest areas emit about **4×** more than the CBD.
- District population density is positively correlated with CO2 (**r = +0.45**).

A possible explanation: main roads in Thonburi and the outer areas are through-routes for trucks and suburban traffic, while the CBD has rail transit and restrictions on heavy vehicles. This data, however, **shows correlation, not causation**.

---

## 5. Limitations

1. **The CO2 proxy is not a real CO2 measurement.** It is estimated from vehicles in the image and ignores speed, distance travelled, and idling at traffic lights.
2. **Emission factors come from mixed sources.** Cars, motorcycles and buses use European values (Wikipedia); only trucks use a Bangkok driving-cycle value.
3. **Small sample.** 22 cameras in 12 districts over one week, so the correlations carry high uncertainty.
4. **YOLO counting quality** drops at night and for motorcycles, and each camera sees a different width of road.
5. **Land price and population are area-level values** (500 m grid / district), not values at the exact camera location.

---

## 6. Conclusion

- We built a complete pipeline: CCTV images → YOLO vehicle counts → 5 scraped supporting sources → DuckLake Bronze/Silver/Gold → Streamlit dashboard.
- **Thonburi consistently has higher traffic CO2** (about 1.8–2×), even though the single highest hotspot is in Ratchathewi on the Phra Nakhon side.
- **Heavy vehicles are the main driver**: trucks and buses are just 18% of vehicles but emit 56% of CO2.
- **Areas with cheaper land and denser population have higher CO2**, suggesting that the burden of traffic emissions may fall on areas with fewer alternatives, which deserves further study with more data.

**Future work:** more cameras and a longer collection period, Thai emission factors for every vehicle type, comparison with real air-quality data (e.g. PM2.5 / NO2 stations), and a vehicle-counting model that performs better at night.
