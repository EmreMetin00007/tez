import math
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def ensure_datetime(s):
    return pd.to_datetime(s, errors="coerce")

def metric_pack(y_true, y_pred):
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    return {
        "MAE": mean_absolute_error(y, p),
        "RMSE": math.sqrt(mean_squared_error(y, p)),
        "R2": r2_score(y, p) if len(y) > 1 and np.var(y) > 0 else np.nan,
        "wMAPE_%": 100 * np.sum(np.abs(y - p)) / max(np.sum(np.abs(y)), 1e-9),
        "Trend_Dogrulugu_%": (
            100 * np.mean(np.sign(np.diff(y)) == np.sign(np.diff(p)))
            if len(y) > 1 else np.nan
        ),
    }

def seasonal_features(dates):
    dates = pd.to_datetime(dates)
    X = pd.DataFrame({"t": np.arange(len(dates), dtype=float)})
    pos = dates.dt.month / 12.0
    for m in range(1, 13):
        X[f"month_{m}"] = (dates.dt.month == m).astype(int)
    for k in [1, 2, 3]:
        X[f"sin_{k}"] = np.sin(2 * np.pi * k * pos)
        X[f"cos_{k}"] = np.cos(2 * np.pi * k * pos)
    X["year"] = dates.dt.year
    return X

def add_lag_rolling_features(frame, target, support_cols=None, rich=True):
    s = frame.copy().reset_index(drop=True)
    X = seasonal_features(s["date"])
    y = s[target].astype(float)

    for lag in [1, 2, 3, 6, 12, 24]:
        X[f"{target}_lag_{lag}"] = y.shift(lag)

    shifted = y.shift(1)
    for r in [3, 6, 12]:
        X[f"{target}_roll_mean_{r}"] = shifted.rolling(r).mean()
        X[f"{target}_roll_std_{r}"] = shifted.rolling(r).std()
        X[f"{target}_roll_min_{r}"] = shifted.rolling(r).min()
        X[f"{target}_roll_max_{r}"] = shifted.rolling(r).max()

    X[f"{target}_diff_1"] = y.shift(1) - y.shift(2)
    X[f"{target}_diff_3"] = y.shift(1) - y.shift(4)
    X[f"{target}_ratio_1_3mean"] = y.shift(1) / (y.shift(1).rolling(3).mean() + 1e-6)
    X[f"{target}_ratio_1_12mean"] = y.shift(1) / (y.shift(1).rolling(12).mean() + 1e-6)

    if support_cols is None:
        support_cols = [c for c in s.columns if c not in ["date", "is_anomaly", target]]

    for col in support_cols:
        if col in ["date", "is_anomaly", target]:
            continue
        series = pd.to_numeric(s[col], errors="coerce").fillna(0)
        for lag in ([1, 2, 3, 12] if rich else [1, 12]):
            X[f"{col}_lag_{lag}"] = series.shift(lag)
        if rich:
            X[f"{col}_roll_mean_3"] = series.shift(1).rolling(3).mean()

    data = pd.concat([s[["date", target, "is_anomaly"]], X], axis=1).dropna().reset_index(drop=True)
    return data
