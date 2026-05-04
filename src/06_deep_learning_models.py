import pandas as pd
import numpy as np
from config import OUT_DIR, TEST_START, RANDOM_STATE
from utils import add_lag_rolling_features, metric_pack

def main():
    # Hafif ve güvenli sürüm: TensorFlow varsa LSTM/GRU dener, yoksa dosya oluşturup atlar.
    try:
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout
        from tensorflow.keras.callbacks import EarlyStopping
        from sklearn.preprocessing import StandardScaler
    except Exception as e:
        pd.DataFrame([{
            "Target": "count_m15",
            "Model": "LSTM/GRU",
            "Status": f"Skipped because TensorFlow is not available: {e}"
        }]).to_csv(OUT_DIR / "lstm_gru_results.csv", index=False, encoding="utf-8-sig")
        print("[WARN] TensorFlow unavailable. Deep learning skipped.")
        return

    monthly = pd.read_csv(OUT_DIR / "monthly_features_mta_dfy.csv", parse_dates=["date"])
    target = "count_m15"
    data = add_lag_rolling_features(monthly, target)
    train = data["date"] < TEST_START
    test_norm = (data["date"] >= TEST_START) & (~data["is_anomaly"].astype(bool))
    feat_cols = [c for c in data.columns if c not in ["date", target, "is_anomaly"]]

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(data.loc[train, feat_cols])
    Xte = scaler.transform(data.loc[test_norm, feat_cols])
    ytr = np.log1p(data.loc[train, target].astype(float).values)
    yte = data.loc[test_norm, target].astype(float).values

    # Dense özellikleri tek zaman adımlı sequence olarak kullanılır.
    Xtr_seq = Xtr.reshape((Xtr.shape[0], 1, Xtr.shape[1]))
    Xte_seq = Xte.reshape((Xte.shape[0], 1, Xte.shape[1]))

    rows = []
    for name, layer in [("LSTM", LSTM), ("GRU", GRU), ("Weighted-GRU", GRU)]:
        tf.keras.utils.set_random_seed(RANDOM_STATE)
        model = Sequential([
            layer(32, input_shape=(Xtr_seq.shape[1], Xtr_seq.shape[2])),
            Dropout(0.1),
            Dense(16, activation="relu"),
            Dense(1)
        ])
        model.compile(optimizer="adam", loss="mse")
        sample_weight = None
        if name == "Weighted-GRU":
            sample_weight = 1 + (np.expm1(ytr) > np.quantile(np.expm1(ytr), 0.80)).astype(float)
        model.fit(
            Xtr_seq, ytr,
            epochs=80, batch_size=16, verbose=0,
            sample_weight=sample_weight,
            callbacks=[EarlyStopping(patience=8, restore_best_weights=True)]
        )
        pred = np.maximum(0, np.expm1(model.predict(Xte_seq, verbose=0).ravel()))
        rows.append({"Target": target, "Model": name, **metric_pack(yte, pred)})

    pd.DataFrame(rows).to_csv(OUT_DIR / "lstm_gru_results.csv", index=False, encoding="utf-8-sig")
    print("[OK] Deep learning models completed.")

if __name__ == "__main__":
    main()
