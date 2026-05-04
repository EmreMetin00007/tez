import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from config import OUT_DIR, TEST_START
from utils import seasonal_features, metric_pack

def main():
    monthly = pd.read_csv(OUT_DIR / "monthly_features_mta_dfy.csv", parse_dates=["date"])
    target = "count_m15"

    X = seasonal_features(monthly["date"])
    y = monthly[target].astype(float)

    train = monthly["date"] < TEST_START
    test_all = monthly["date"] >= TEST_START
    test_norm = test_all & (~monthly["is_anomaly"].astype(bool))

    model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    model.fit(X.loc[train], y.loc[train])

    preds = monthly[["date", target, "is_anomaly"]].copy()
    preds["yhat"] = model.predict(X)
    residual = y.loc[train] - preds.loc[train, "yhat"]
    q10, q90 = np.quantile(residual, [0.10, 0.90])
    preds["yhat_lower"] = preds["yhat"] + q10
    preds["yhat_upper"] = preds["yhat"] + q90

    rows = []
    for name, mask in [("Tüm test dönemi", test_all), ("Normal dönem", test_norm)]:
        rows.append({
            "Model": "Prophet-style baseline",
            "Senaryo": name,
            **metric_pack(y.loc[mask], preds.loc[mask, "yhat"])
        })
    pd.DataFrame(rows).to_csv(OUT_DIR / "prophet_style_metrics.csv", index=False, encoding="utf-8-sig")
    preds.to_csv(OUT_DIR / "prophet_style_tahmin_sonucu.csv", index=False, encoding="utf-8-sig")
    print("[OK] Prophet-style baseline completed.")

if __name__ == "__main__":
    main()
