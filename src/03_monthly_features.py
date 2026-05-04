import pandas as pd
import numpy as np
from config import OUT_DIR

def main():
    path = OUT_DIR / "earthquakes_with_mta_fault_distance.csv"
    if not path.exists():
        path = OUT_DIR / "cleaned_earthquake_catalog_1990_2025.csv"

    df = pd.read_csv(path, parse_dates=["date"])
    df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
    df["count_all_event"] = 1
    df["is_m15"] = (df["Magnitude"] >= 1.5).astype(int)
    df["is_m25"] = (df["Magnitude"] >= 2.5).astype(int)
    df["is_m3"] = (df["Magnitude"] >= 3.0).astype(int)

    agg = {
        "count_all": ("count_all_event", "sum"),
        "count_m15": ("is_m15", "sum"),
        "count_m25": ("is_m25", "sum"),
        "count_m3": ("is_m3", "sum"),
        "mean_mag": ("Magnitude", "mean"),
        "median_mag": ("Magnitude", "median"),
        "max_mag": ("Magnitude", "max"),
        "mean_depth": ("Depth", "mean"),
    }

    if "nearest_mta_fault_km" in df.columns:
        agg.update({
            "mean_mta_fault_km": ("nearest_mta_fault_km", "mean"),
            "median_mta_fault_km": ("nearest_mta_fault_km", "median"),
            "min_mta_fault_km": ("nearest_mta_fault_km", "min"),
            "share_mta_fault_5km": ("mta_fault_band_5km", "mean"),
            "share_mta_fault_10km": ("mta_fault_band_10km", "mean"),
            "share_mta_fault_25km": ("mta_fault_band_25km", "mean"),
        })

    monthly = df.groupby("month").agg(**agg).reset_index().rename(columns={"month": "date"})
    months = pd.date_range(monthly["date"].min(), monthly["date"].max(), freq="MS")
    monthly = monthly.set_index("date").reindex(months).rename_axis("date").reset_index()

    for col in ["count_all", "count_m15", "count_m25", "count_m3"]:
        monthly[col] = monthly[col].fillna(0)

    # Eksik özetler için ileri/geri doldurma veya sıfır
    for col in monthly.columns:
        if col != "date":
            monthly[col] = monthly[col].fillna(0)

    # Basit anomali etiketi: M≥1.5 serisinin üst uç ayları
    q95 = monthly["count_m15"].quantile(0.95)
    monthly["is_anomaly"] = monthly["count_m15"] >= q95

    monthly.to_csv(OUT_DIR / "monthly_features_mta_dfy.csv", index=False, encoding="utf-8-sig")
    monthly[["date", "count_all", "count_m15", "count_m25", "count_m3", "is_anomaly"]].to_csv(
        OUT_DIR / "monthly_counts.csv", index=False, encoding="utf-8-sig"
    )
    monthly[["date", "mean_mag", "median_mag", "max_mag", "mean_depth"]].to_csv(
        OUT_DIR / "monthly_magnitude.csv", index=False, encoding="utf-8-sig"
    )
    print("[OK] monthly feature files written.")

if __name__ == "__main__":
    main()
