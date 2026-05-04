import pandas as pd
import numpy as np
from pathlib import Path
from config import AFAD_CSV, OUT_DIR, LAT_MIN, LAT_MAX, LON_MIN, LON_MAX, START_DATE, END_DATE
from utils import ensure_datetime

def normalize_columns(df):
    # Olası kolon adlarını standartlaştırır.
    mapping = {}
    for c in df.columns:
        cl = c.lower().strip()
        if cl in ["date", "datetime", "time", "tarih", "origin_time"]:
            mapping[c] = "date"
        elif cl in ["latitude", "lat", "enlem"]:
            mapping[c] = "Latitude"
        elif cl in ["longitude", "lon", "long", "boylam"]:
            mapping[c] = "Longitude"
        elif cl in ["depth", "depth(km)", "derinlik"]:
            mapping[c] = "Depth"
        elif cl in ["magnitude", "mag", "mw", "ml", "büyüklük", "buyukluk"]:
            mapping[c] = "Magnitude"
        elif cl in ["eventid", "event_id", "id", "olayid"]:
            mapping[c] = "EventID"
    return df.rename(columns=mapping)

def main():
    if not AFAD_CSV.exists():
        raise FileNotFoundError(f"AFAD CSV not found: {AFAD_CSV}. Put your file as data/data.csv")

    df = pd.read_csv(AFAD_CSV)
    df = normalize_columns(df)

    required = ["date", "Latitude", "Longitude", "Depth", "Magnitude"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Existing columns: {list(df.columns)}")

    df["date"] = ensure_datetime(df["date"])
    for col in ["Latitude", "Longitude", "Depth", "Magnitude"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["date", "Latitude", "Longitude", "Depth", "Magnitude"])
    df = df[(df["date"] >= START_DATE) & (df["date"] <= END_DATE)]
    df = df[(df["Latitude"].between(LAT_MIN, LAT_MAX)) & (df["Longitude"].between(LON_MIN, LON_MAX))]
    df.loc[df["Depth"] < 0, "Depth"] = 0

    if "EventID" in df.columns:
        df = df.drop_duplicates(subset=["EventID"])
    else:
        df = df.drop_duplicates(subset=["date", "Latitude", "Longitude", "Depth", "Magnitude"])
        df["EventID"] = range(1, len(df) + 1)

    df = df.sort_values("date").reset_index(drop=True)
    out = OUT_DIR / "cleaned_earthquake_catalog_1990_2025.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")

    summary = {
        "n_records": int(len(df)),
        "date_min": str(df["date"].min()),
        "date_max": str(df["date"].max()),
        "lat_min": float(df["Latitude"].min()),
        "lat_max": float(df["Latitude"].max()),
        "lon_min": float(df["Longitude"].min()),
        "lon_max": float(df["Longitude"].max()),
        "mag_min": float(df["Magnitude"].min()),
        "mag_max": float(df["Magnitude"].max()),
        "depth_min": float(df["Depth"].min()),
        "depth_max": float(df["Depth"].max()),
    }
    pd.Series(summary).to_json(OUT_DIR / "data_quality_summary.json", force_ascii=False, indent=2)
    print(f"[OK] cleaned catalog written: {out}")

if __name__ == "__main__":
    main()
