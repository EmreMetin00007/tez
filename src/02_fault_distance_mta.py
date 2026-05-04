import zipfile
from pathlib import Path
import pandas as pd
import numpy as np
import geopandas as gpd
from shapely.geometry import Point
from config import OUT_DIR, MTA_DFY_ZIP, LAT_MIN, LAT_MAX, LON_MIN, LON_MAX

def extract_zip(zip_path, target_dir):
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(target_dir)
    return target_dir

def find_vector_file(folder):
    for ext in ["*.geojson", "*.json", "*.shp"]:
        files = list(folder.rglob(ext))
        if files:
            return files[0]
    raise FileNotFoundError("No GeoJSON/Shapefile found in extracted DFY zip.")

def main():
    catalog_path = OUT_DIR / "cleaned_earthquake_catalog_1990_2025.csv"
    if not catalog_path.exists():
        raise FileNotFoundError("Run 01_preprocess_afad.py first.")
    if not MTA_DFY_ZIP.exists():
        raise FileNotFoundError(f"MTA/DFY zip not found: {MTA_DFY_ZIP}")

    df = pd.read_csv(catalog_path, parse_dates=["date"])
    extract_dir = OUT_DIR / "mta_dfy_extract"
    extract_zip(MTA_DFY_ZIP, extract_dir)
    vec_file = find_vector_file(extract_dir)

    faults = gpd.read_file(vec_file)
    if faults.crs is None:
        faults = faults.set_crs("EPSG:4326")
    faults = faults.to_crs("EPSG:4326")

    # Marmara bbox ile filtre
    bbox = gpd.GeoDataFrame(
        geometry=[Point(LON_MIN, LAT_MIN).buffer(0.01).envelope.union(Point(LON_MAX, LAT_MAX).buffer(0.01).envelope)],
        crs="EPSG:4326"
    )
    faults_marmara = faults.cx[LON_MIN-0.5:LON_MAX+0.5, LAT_MIN-0.5:LAT_MAX+0.5].copy()
    if len(faults_marmara) == 0:
        faults_marmara = faults.copy()

    # Mesafe için metrik projeksiyon
    quakes = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["Longitude"], df["Latitude"]),
        crs="EPSG:4326"
    ).to_crs("EPSG:3857")
    faults_m = faults_marmara.to_crs("EPSG:3857")

    # Spatial index ile en yakın fay mesafesi
    joined = gpd.sjoin_nearest(
        quakes,
        faults_m[["geometry"] + [c for c in faults_m.columns if c != "geometry"][:8]],
        how="left",
        distance_col="nearest_mta_fault_m"
    )
    joined["nearest_mta_fault_km"] = joined["nearest_mta_fault_m"] / 1000.0

    out_df = pd.DataFrame(joined.drop(columns="geometry"))
    out_df["mta_fault_band_5km"] = out_df["nearest_mta_fault_km"] <= 5
    out_df["mta_fault_band_10km"] = out_df["nearest_mta_fault_km"] <= 10
    out_df["mta_fault_band_25km"] = out_df["nearest_mta_fault_km"] <= 25
    out_df["mta_fault_band_50km"] = out_df["nearest_mta_fault_km"] <= 50

    out_path = OUT_DIR / "earthquakes_with_mta_fault_distance.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    faults_marmara.to_crs("EPSG:4326").to_file(OUT_DIR / "mta_dfy_marmara_faults.geojson", driver="GeoJSON")

    summary = {
        "mta_total_fault_features": int(len(faults)),
        "marmara_fault_features": int(len(faults_marmara)),
        "mean_nearest_fault_km": float(out_df["nearest_mta_fault_km"].mean()),
        "median_nearest_fault_km": float(out_df["nearest_mta_fault_km"].median()),
        "share_5km": float(out_df["mta_fault_band_5km"].mean()),
        "share_10km": float(out_df["mta_fault_band_10km"].mean()),
        "share_25km": float(out_df["mta_fault_band_25km"].mean()),
    }
    pd.Series(summary).to_json(OUT_DIR / "fault_distance_summary.json", force_ascii=False, indent=2)
    print(f"[OK] fault distance output written: {out_path}")

if __name__ == "__main__":
    main()
