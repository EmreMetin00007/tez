import time
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from config import OUT_DIR, TEST_START, RANDOM_STATE
from utils import add_lag_rolling_features, metric_pack

def make_models():
    return {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=5.0)),
        "Random Forest": RandomForestRegressor(n_estimators=180, min_samples_leaf=3, max_features="sqrt", random_state=RANDOM_STATE, n_jobs=1),
        "Extra Trees": ExtraTreesRegressor(n_estimators=220, min_samples_leaf=2, max_features="sqrt", random_state=RANDOM_STATE, n_jobs=1),
        "XGBoost": XGBRegressor(n_estimators=180, max_depth=3, learning_rate=0.04, subsample=0.85, colsample_bytree=0.85, reg_lambda=5, objective="reg:squarederror", random_state=RANDOM_STATE, n_jobs=1, verbosity=0),
        "LightGBM": LGBMRegressor(n_estimators=180, num_leaves=15, learning_rate=0.04, min_child_samples=8, subsample=0.85, colsample_bytree=0.85, reg_lambda=5, random_state=RANDOM_STATE, verbosity=-1, n_jobs=1),
        "CatBoost": CatBoostRegressor(iterations=180, depth=4, learning_rate=0.04, l2_leaf_reg=5, loss_function="RMSE", random_seed=RANDOM_STATE, verbose=False, thread_count=1),
    }

def evaluate_target(monthly, target):
    data = add_lag_rolling_features(monthly, target)
    train = data["date"] < TEST_START
    test_norm = (data["date"] >= TEST_START) & (~data["is_anomaly"].astype(bool))
    feat_cols = [c for c in data.columns if c not in ["date", target, "is_anomaly"]]

    Xtr, ytr = data.loc[train, feat_cols], data.loc[train, target].astype(float)
    Xte, yte = data.loc[test_norm, feat_cols], data.loc[test_norm, target].astype(float)

    rows = []
    pred_df = pd.DataFrame({"date": data.loc[test_norm, "date"].to_numpy(), "actual": yte.to_numpy()})

    for name, model in make_models().items():
        t0 = time.time()
        if target.startswith("count"):
            model.fit(Xtr, np.log1p(ytr))
            pred = np.maximum(0, np.expm1(model.predict(Xte)))
        else:
            model.fit(Xtr, ytr)
            pred = model.predict(Xte)
        rows.append({"Target": target, "Model": name, "Scenario": "normal", "Train_s": time.time() - t0, **metric_pack(yte, pred)})
        pred_df[name] = pred

    result = pd.DataFrame(rows).sort_values(["wMAPE_%", "RMSE"])
    top3 = result.head(3)["Model"].tolist()
    ens = np.mean([pred_df[m].values for m in top3], axis=0)
    result = pd.concat([result, pd.DataFrame([{
        "Target": target, "Model": "Top-3 Ensemble", "Scenario": "normal", **metric_pack(yte, ens)
    }])], ignore_index=True).sort_values(["wMAPE_%", "RMSE"])
    pred_df["Top-3 Ensemble"] = ens
    return result, pred_df

def main():
    monthly = pd.read_csv(OUT_DIR / "monthly_features_mta_dfy.csv", parse_dates=["date"])
    all_results = []
    for target in ["count_all", "count_m15", "count_m3"]:
        res, pred = evaluate_target(monthly, target)
        all_results.append(res)
        pred.to_csv(OUT_DIR / f"ml_predictions_{target}.csv", index=False, encoding="utf-8-sig")
        print(target, res.iloc[0].to_dict())
    pd.concat(all_results, ignore_index=True).to_csv(OUT_DIR / "genis_katalog_guclu_model_karsilastirma.csv", index=False, encoding="utf-8-sig")
    print("[OK] ML model comparison completed.")

if __name__ == "__main__":
    main()
