import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from config import OUT_DIR

def save_yearly_chart():
    monthly = pd.read_csv(OUT_DIR / "monthly_features_mta_dfy.csv", parse_dates=["date"])
    yearly = monthly.groupby(monthly["date"].dt.year).agg(
        count_all=("count_all", "sum"),
        count_m15=("count_m15", "sum")
    ).reset_index().rename(columns={"date": "year"})
    plt.figure(figsize=(10, 5))
    plt.plot(yearly["year"], yearly["count_all"], marker="o", label="Tüm kayıtlar")
    plt.plot(yearly["year"], yearly["count_m15"], marker="o", label="M≥1.5")
    plt.xlabel("Yıl")
    plt.ylabel("Deprem sayısı")
    plt.title("Yıllık deprem sayısı")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "yillik_deprem_sayisi.png", dpi=170, bbox_inches="tight")
    plt.close()

def save_fault_distribution():
    path = OUT_DIR / "earthquakes_with_mta_fault_distance.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    plt.figure(figsize=(8, 5))
    plt.hist(df["nearest_mta_fault_km"].clip(upper=50), bins=40)
    plt.xlabel("En yakın diri fay uzaklığı (km)")
    plt.ylabel("Deprem sayısı")
    plt.title("Fay uzaklığı dağılımı")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fault_distance_distribution.png", dpi=170, bbox_inches="tight")
    plt.close()

def save_segment_prediction_chart():
    path = OUT_DIR / "best_segment_panel_predictions_normal.csv"
    if not path.exists():
        return
    pred = pd.read_csv(path, parse_dates=["date"])
    plt.figure(figsize=(10, 5))
    plt.plot(pred["date"], pred["actual"], marker="o", label="Gerçek")
    plt.plot(pred["date"], pred["pred"], marker="o", label="Tahmin: LightGBM")
    plt.xlabel("Ay")
    plt.ylabel("M≥1.5 deprem sayısı")
    plt.title("Fay/segment panel LightGBM gerçek-tahmin karşılaştırması")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_segment_panel_gercek_tahmin.png", dpi=170, bbox_inches="tight")
    plt.close()

def save_model_comparison_chart():
    rows = []
    # Bilinen özet değerleri kullan; istenirse CSV'den okuyarak güncellenebilir.
    rows.append({"Yaklaşım": "Top-3 Ensemble", "wMAPE": 16.124})
    rows.append({"Yaklaşım": "Quantile GB", "wMAPE": 14.194})
    rows.append({"Yaklaşım": "Grid uzay-zaman", "wMAPE": 27.249})
    rows.append({"Yaklaşım": "Fay/segment LightGBM", "wMAPE": 11.899})
    rows.append({"Yaklaşım": "Segment + conformal", "wMAPE": 16.667})
    df = pd.DataFrame(rows)

    plt.figure(figsize=(9, 5))
    plt.bar(df["Yaklaşım"], df["wMAPE"])
    plt.ylabel("wMAPE (%)")
    plt.title("Yenilikçi yaklaşım modellerinin wMAPE karşılaştırması")
    plt.xticks(rotation=25, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_yenilikci_yaklasim_wmape_karsilastirma.png", dpi=170, bbox_inches="tight")
    plt.close()

def main():
    save_yearly_chart()
    save_fault_distribution()
    save_model_comparison_chart()
    save_segment_prediction_chart()
    print("[OK] Figures created.")

if __name__ == "__main__":
    main()
