import pandas as pd
import numpy as np
from config import OUT_DIR, TEST_START
from utils import add_lag_rolling_features, metric_pack
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

def add_extra_features():
    path = OUT_DIR / "earthquakes_with_mta_fault_distance.csv"
    if not path.exists():
        raise FileNotFoundError("Need earthquake catalog with fault distance.")
    cat = pd.read_csv(path, parse_dates=["date"])
    monthly = pd.read_csv(OUT_DIR / "monthly_features_mta_dfy.csv", parse_dates=["date"])
    cat["month"] = cat["date"].dt.to_period("M").dt.to_timestamp()
    cat["energy_proxy"] = np.power(10.0, 1.5 * cat["Magnitude"].clip(lower=0) + 4.8)

    energy = cat.groupby("month").agg(
        log10_energy_sum=("energy_proxy", lambda s: np.log10(s.sum()) if s.sum() > 0 else 0),
        energy_event_mean=("energy_proxy", lambda s: np.log10(s.mean()) if s.mean() > 0 else 0),
    ).reset_index().rename(columns={"month": "date"})

    cat["lon_region"] = pd.cut(cat["Longitude"], bins=[25.5, 27.5, 29.5, 31.5], labels=["west", "central", "east"], include_lowest=True)
    reg = cat.pivot_table(index="month", columns="lon_region", values="EventID", aggfunc="count", fill_value=0).reset_index().rename(columns={"month": "date"})
    reg.columns = ["date"] + [f"region_count_{c}" for c in reg.columns[1:]]

    enhanced = monthly.merge(energy, on="date", how="left").merge(reg, on="date", how="left").fillna(0)
    enhanced.to_csv(OUT_DIR / "enhanced_monthly_features_extra_tests.csv", index=False, encoding="utf-8-sig")
    return enhanced

def main():
    enhanced = add_extra_features()
    target = "count_m15"
    data = add_lag_rolling_features(enhanced, target)
    train = data["date"] < TEST_START
    test_norm = (data["date"] >= TEST_START) & (~data["is_anomaly"].astype(bool))
    feat_cols = [c for c in data.columns if c not in ["date", target, "is_anomaly"]]

    Xtr, ytr = data.loc[train, feat_cols], data.loc[train, target].astype(float)
    Xte, yte = data.loc[test_norm, feat_cols], data.loc[test_norm, target].astype(float)

    models = {
        "Random Forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=3, max_features="sqrt", random_state=42, n_jobs=1),
        "Extra Trees": ExtraTreesRegressor(n_estimators=110, min_samples_leaf=2, max_features="sqrt", random_state=42, n_jobs=1),
        "XGBoost": XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.045, subsample=0.85, colsample_bytree=0.85, reg_lambda=5, objective="reg:squarederror", random_state=42, n_jobs=1, verbosity=0),
        "LightGBM": LGBMRegressor(n_estimators=100, num_leaves=15, learning_rate=0.045, min_child_samples=8, subsample=0.85, colsample_bytree=0.85, reg_lambda=5, random_state=42, verbosity=-1, n_jobs=1),
    }

    rows = []
    pred_df = pd.DataFrame({"date": data.loc[test_norm, "date"], "actual": yte.values})
    for name, model in models.items():
        model.fit(Xtr, np.log1p(ytr))
        pred = np.maximum(0, np.expm1(model.predict(Xte)))
        rows.append({"Target": target, "Model": name, "Scenario": "normal", **metric_pack(yte, pred)})
        pred_df[name] = pred

    res = pd.DataFrame(rows).sort_values("wMAPE_%")
    top3 = res.head(3)["Model"].tolist()
    ens = np.mean([pred_df[m].values for m in top3], axis=0)
    res = pd.concat([res, pd.DataFrame([{"Target": target, "Model": "Top-3 Ensemble", "Scenario": "normal", **metric_pack(yte, ens)}])], ignore_index=True)
    pred_df["Top-3 Ensemble"] = ens

    res.sort_values("wMAPE_%").to_csv(OUT_DIR / "ek_gelistirme_model_sonuclari.csv", index=False, encoding="utf-8-sig")
    pred_df.to_csv(OUT_DIR / "extra_pred_count_m15_normal.csv", index=False, encoding="utf-8-sig")
    print("[OK] Extra feature tests completed.")

if __name__ == "__main__":
    main()
