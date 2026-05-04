# Marmara Deprem Tezi - Kod Paketi

Bu paket, tez çalışmasında yapılan analizlerin yeniden üretilebilmesi için hazırlanmış Python kodlarını içerir.

## Kapsam

Kodlar aşağıdaki aşamaları kapsar:

1. AFAD deprem kataloğu veri temizleme ve ön işleme
2. MTA/DFY diri fay verisi ile fay uzaklığı hesaplama
3. Aylık zaman serisi ve özellik mühendisliği
4. Prophet-style baseline model
5. Random Forest, Extra Trees, XGBoost, LightGBM, CatBoost ve Top-3 Ensemble modelleri
6. LSTM / GRU / Weighted-GRU derin öğrenme denemeleri
7. Quantile Gradient Boosting, Poisson, Negative Binomial ve iki aşamalı normal/anomali modeli
8. Ek özellik geliştirme denemeleri
9. Grid tabanlı uzay-zaman model
10. Fay/segment bazlı panel LightGBM modeli
11. Grafik ve çıktı üretimi

## Gerekli veri dosyaları

Kodları çalıştırmadan önce aşağıdaki dosyaları `data/` klasörüne koy:

- `data.csv`  
  AFAD deprem kataloğu. Önerilen kolonlar: `Date`, `Latitude`, `Longitude`, `Depth`, `Magnitude`, `EventID`
- `DFY_GEO_WGS84.zip`  
  MTA/DFY WGS84 diri fay vektör verisi. Zip içinde shapefile veya GeoJSON olabilir.

Not: Eğer elinde daha önce oluşturulmuş `earthquakes_with_mta_fault_distance.csv` varsa, bazı adımlarda fay uzaklığı tekrar hesaplamadan devam edebilirsin.

## Kurulum

```bash
pip install -r requirements.txt
```

## Hızlı çalıştırma

Tüm akışı çalıştırmak için:

```bash
python run_all.py
```

Aşama aşama çalıştırmak için:

```bash
python src/01_preprocess_afad.py
python src/02_fault_distance_mta.py
python src/03_monthly_features.py
python src/04_prophet_style_baseline.py
python src/05_ml_models.py
python src/06_deep_learning_models.py
python src/07_extra_approaches.py
python src/08_extra_feature_tests.py
python src/09_grid_segment_models.py
python src/10_make_figures.py
```

## Önemli nihai sonuç

Son geliştirme yaklaşımında en başarılı model:

- Model: Fay/segment bazlı panel LightGBM
- Hedef: Normal dönem M≥1.5 aylık deprem sayısı
- wMAPE: %11.899
- R²: 0.845
- MAE: 20.310
- RMSE: 25.243

## Çıktı klasörü

Tüm CSV ve PNG çıktıları `outputs/` klasörüne yazılır.

## Uyarı

Bu kodlar deterministik deprem tahmini için değil, geçmiş veriye dayalı aylık deprem aktivitesi analizi ve model karşılaştırması içindir.
