import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from config import OUT_DIR, TEST_START, RANDOM_STATE
from utils import add_lag_rolling_features, metric_pack

def main():
    monthly = pd.read_csv(OUT_DIR / "monthly_features_mta_dfy.csv", parse_dates=["date"])
    target = "count_m15"
    data = add_lag_rolling_features(monthly, target)
    train = data["date"] < TEST_START
    test_norm = (data["date"] >= TEST_START) & (~data["is_anomaly"].astype(bool))
    feat_cols = [c for c in data.columns if c not in ["date", target, "is_anomaly"]]

    Xtr, ytr = data.loc[train, feat_cols], data.loc[train, target].astype(float)
    Xte, yte = data.loc[test_norm, feat_cols], data.loc[test_norm, target].astype(float)

    rows = []

    # Quantile Gradient Boosting
    preds = {}
    for q, alpha in [("q10", 0.10), ("q50", 0.50), ("q90", 0.90)]:
        qmodel = GradientBoostingRegressor(loss="quantile", alpha=alpha, n_estimators=220, max_depth=3, learning_rate=0.04, random_state=RANDOM_STATE)
        qmodel.fit(Xtr, ytr)
        preds[q] = np.maximum(0, qmodel.predict(Xte))
    coverage = np.mean((yte >= preds["q10"]) & (yte <= preds["q90"])) * 100
    rows.append({
        "Approach": "Quantile Gradient Boosting",
        "Model": "Q10-Q50-Q90",
        "Coverage_%": coverage,
        **metric_pack(yte, preds["q50"])
    })

    # Two-stage anomaly + regression
    clf = RandomForestClassifier(n_estimators=150, random_state=RANDOM_STATE, min_samples_leaf=3)
    clf.fit(Xtr, data.loc[train, "is_anomaly"].astype(int))
    reg_norm = RandomForestRegressor(n_estimators=150, random_state=RANDOM_STATE, min_samples_leaf=3)
    reg_norm.fit(Xtr, np.log1p(ytr))
    pred_two = np.maximum(0, np.expm1(reg_norm.predict(Xte)))
    rows.append({"Approach": "Two-stage normal/anomaly", "Model": "RF classifier + RF regressor", "Coverage_%": np.nan, **metric_pack(yte, pred_two)})

    # Poisson
    pois = make_pipeline(StandardScaler(), PoissonRegressor(alpha=0.01, max_iter=1000))
    pois.fit(Xtr, np.maximum(0, ytr))
    pred_pois = np.maximum(0, pois.predict(Xte))
    rows.append({"Approach": "Poisson Regression", "Model": "Poisson", "Coverage_%": np.nan, **metric_pack(yte, pred_pois)})

    # Negative Binomial, statsmodels yoksa GLM Poisson alternatifi
    try:
        import statsmodels.api as sm
        Xtr_sm = sm.add_constant(Xtr, has_constant="add")
        Xte_sm = sm.add_constant(Xte, has_constant="add")
        nb = sm.GLM(ytr, Xtr_sm, family=sm.families.NegativeBinomial()).fit()
        pred_nb = np.maximum(0, nb.predict(Xte_sm))
        rows.append({"Approach": "Negative Binomial", "Model": "GLM NB", "Coverage_%": np.nan, **metric_pack(yte, pred_nb)})
    except Exception as e:
        rows.append({"Approach": "Negative Binomial", "Model": f"Skipped: {e}", "Coverage_%": np.nan, "MAE": np.nan, "RMSE": np.nan, "R2": np.nan, "wMAPE_%": np.nan, "Trend_Dogrulugu_%": np.nan})

    pd.DataFrame(rows).to_csv(OUT_DIR / "onerilen_yaklasimlar_karsilastirma.csv", index=False, encoding="utf-8-sig")
    print("[OK] Extra approaches completed.")

if __name__ == "__main__":
    main()
