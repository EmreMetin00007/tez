import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from config import OUT_DIR, TEST_START, LAT_MIN, LON_MIN
from utils import metric_pack

def build_segment_panel(cat, monthly):
    cat = cat.copy()
    cat["month"] = cat["date"].dt.to_period("M").dt.to_timestamp()
    cat["is_m15"] = (cat["Magnitude"] >= 1.5).astype(int)
    cat["is_m3"] = (cat["Magnitude"] >= 3.0).astype(int)

    seg_col = "nearest_mta_segment_name" if "nearest_mta_segment_name" in cat.columns else "nearest_mta_fault_name"
    if seg_col not in cat.columns:
        seg_col = "Location"
    cat[seg_col] = cat[seg_col].fillna("UNKNOWN").astype(str)

    top_segments = cat[seg_col].value_counts().head(25).index.tolist()
    cat["seg_group"] = np.where(cat[seg_col].isin(top_segments), cat[seg_col], "OTHER")

    seg_month = cat.groupby(["month", "seg_group"]).agg(
        count_all=("EventID", "count"),
        count_m15=("is_m15", "sum"),
        count_m3=("is_m3", "sum"),
        mean_mag=("Magnitude", "mean"),
        max_mag=("Magnitude", "max"),
        mean_depth=("Depth", "mean"),
        mean_fault_km=("nearest_mta_fault_km", "mean"),
        min_fault_km=("nearest_mta_fault_km", "min"),
    ).reset_index().rename(columns={"month": "date"})

    all_months = pd.date_range(monthly["date"].min(), monthly["date"].max(), freq="MS")
    segments = sorted(cat["seg_group"].unique())
    idx = pd.MultiIndex.from_product([all_months, segments], names=["date", "seg_group"])
    panel = seg_month.set_index(["date", "seg_group"]).reindex(idx).reset_index()

    for c in ["count_all", "count_m15", "count_m3"]:
        panel[c] = panel[c].fillna(0)
    for c in ["mean_mag", "max_mag", "mean_depth", "mean_fault_km", "min_fault_km"]:
        panel[c] = panel[c].fillna(0)

    static = cat.groupby("seg_group").agg(
        seg_mean_fault_km=("nearest_mta_fault_km", "mean"),
        seg_min_fault_km=("nearest_mta_fault_km", "min"),
        seg_mean_lat=("Latitude", "mean"),
        seg_mean_lon=("Longitude", "mean"),
    ).reset_index()
    panel = panel.merge(static, on="seg_group", how="left")

    global_cols = ["date", "count_m15", "count_m3", "mean_mag", "max_mag", "mean_mta_fault_km", "is_anomaly"]
    available = [c for c in global_cols if c in monthly.columns]
    gm = monthly[available].copy()
    gm = gm.rename(columns={c: f"global_{c}" for c in available if c != "date"})
    panel = panel.merge(gm, on="date", how="left")
    return panel

def add_segment_features(panel, target="count_m15"):
    p = panel.sort_values(["seg_group", "date"]).copy()
    dates = pd.to_datetime(p["date"])
    p["month_num"] = dates.dt.month
    p["year"] = dates.dt.year
    pos = p["month_num"] / 12.0
    for k in [1, 2]:
        p[f"sin_{k}"] = np.sin(2*np.pi*k*pos)
        p[f"cos_{k}"] = np.cos(2*np.pi*k*pos)

    grp = p.groupby("seg_group", group_keys=False)
    for lag in [1, 2, 3, 6, 12]:
        p[f"{target}_lag_{lag}"] = grp[target].shift(lag)
        p[f"count_m3_lag_{lag}"] = grp["count_m3"].shift(lag)
    for r in [3, 6, 12]:
        p[f"{target}_roll_mean_{r}"] = grp[target].shift(1).rolling(r).mean().reset_index(level=0, drop=True)
        p[f"{target}_roll_std_{r}"] = grp[target].shift(1).rolling(r).std().reset_index(level=0, drop=True)

    for gf in [c for c in p.columns if c.startswith("global_") and c != "global_is_anomaly"]:
        monthly_map = p[["date", gf]].drop_duplicates().sort_values("date")
        for lag in [1, 2, 3, 12]:
            shifted = monthly_map.set_index("date")[gf].shift(lag)
            p[f"{gf}_lag_{lag}"] = p["date"].map(shifted)

    p[f"{target}_diff_1"] = p[f"{target}_lag_1"] - p[f"{target}_lag_2"]
    return p.dropna().reset_index(drop=True)

def main():
    cat = pd.read_csv(OUT_DIR / "earthquakes_with_mta_fault_distance.csv", parse_dates=["date"])
    monthly = pd.read_csv(OUT_DIR / "monthly_features_mta_dfy.csv", parse_dates=["date"])
    panel = build_segment_panel(cat, monthly)
    data = add_segment_features(panel, "count_m15")

    exclude = ["date", "seg_group", "count_all", "count_m15", "count_m3", "global_is_anomaly",
               "mean_mag", "max_mag", "mean_depth", "mean_fault_km", "min_fault_km"]
    feat_cols = [c for c in data.columns if c not in exclude]

    train = data["date"] < TEST_START
    test_all = data["date"] >= TEST_START
    test_norm = test_all & (~data["global_is_anomaly"].astype(bool))

    Xtr, ytr = data.loc[train, feat_cols], data.loc[train, "count_m15"].astype(float)
    models = {
        "LightGBM": LGBMRegressor(n_estimators=120, num_leaves=31, learning_rate=0.045, min_child_samples=8, subsample=0.85, colsample_bytree=0.85, reg_lambda=5, random_state=42, verbosity=-1, n_jobs=1),
        "XGBoost": XGBRegressor(n_estimators=120, max_depth=4, learning_rate=0.045, subsample=0.85, colsample_bytree=0.85, reg_lambda=5, objective="reg:squarederror", random_state=42, n_jobs=1, verbosity=0),
        "Extra Trees": ExtraTreesRegressor(n_estimators=130, min_samples_leaf=2, max_features="sqrt", random_state=42, n_jobs=1),
        "Random Forest": RandomForestRegressor(n_estimators=120, min_samples_leaf=3, max_features="sqrt", random_state=42, n_jobs=1),
    }

    rows = []
    for name, model in models.items():
        model.fit(Xtr, np.log1p(ytr))
        for scenario, mask in [("all", test_all), ("normal", test_norm)]:
            Xte = data.loc[mask, feat_cols]
            pred = np.maximum(0, np.expm1(model.predict(Xte)))
            tmp = data.loc[mask, ["date", "seg_group", "count_m15"]].copy()
            tmp["pred"] = pred
            agg = tmp.groupby("date").agg(actual=("count_m15", "sum"), pred=("pred", "sum")).reset_index()
            rows.append({
                "Approach": "Fault/segment panel",
                "Target": "count_m15_total_from_segments",
                "Scenario": scenario,
                "Model": name,
                **metric_pack(agg["actual"], agg["pred"])
            })
            if name == "LightGBM" and scenario == "normal":
                agg.to_csv(OUT_DIR / "best_segment_panel_predictions_normal.csv", index=False, encoding="utf-8-sig")
                diff = agg.copy()
                diff["fark"] = diff["pred"] - diff["actual"]
                diff["mutlak_fark"] = diff["fark"].abs()
                diff["yuzde_hata_%"] = 100 * diff["mutlak_fark"] / np.maximum(diff["actual"], 1e-9)
                diff.to_csv(OUT_DIR / "segment_panel_aylik_gercek_tahmin_farklari.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame(rows).sort_values(["Scenario", "wMAPE_%"]).to_csv(
        OUT_DIR / "fault_segment_panel_model_results.csv", index=False, encoding="utf-8-sig"
    )
    print("[OK] Grid/fault-segment models completed.")

if __name__ == "__main__":
    main()
