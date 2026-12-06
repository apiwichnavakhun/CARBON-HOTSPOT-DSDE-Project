# Vehicle Counting & Camera Sampling Reference Scripts

This folder archives the upstream preprocessing and computer-vision scripts used to select the 22 Bangkok CCTV cameras and count vehicles per frame before entering the Lakehouse pipeline:

1. `01_create_template.py` — Classifies candidate CCTV cameras by road type and Bangkok zone side (Phra Nakhon vs. Thonburi) using OpenStreetMap Overpass queries.
2. `02_camera_sampling.py` — Performs spatially stratified camera sampling using UTM Zone 47N coordinates.
3. `03_image_quality_check.py` — Filters blank, dark, and glitched CCTV frames across the capture window (`2026-08-25` to `2026-08-31`).
4. `04_count_vehicle.py` — Runs YOLO vehicle detection (`car`, `motorcycle`, `bus`, `truck`) on valid frames to generate frame-level vehicle counts.

> **Note:** These scripts are preserved for methodological transparency and depend on the external raw CCTV image archive, shared `src.config`, and YOLO `Models/` weights (not committed to this repository due to file size). Their finalized output is already materialized in `raw_data/vehicle_counts.csv`, which feeds directly into `lakehouse_pipeline.ipynb`.
