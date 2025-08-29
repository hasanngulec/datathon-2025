# 🚀 Datathon 2025 - Session Value Prediction

Bu proje, BTK Akademi Datathon 2025 yarışması için geliştirilmiş bir **session value prediction** pipeline'ıdır.

## 📊 Proje Hakkında

### 🎯 Görev
E-ticaret sitesindeki kullanıcı seanslarının `session_value` değerini tahmin etmek.

### 📈 Veri Seti
- **Train**: 141,219 event satırı → 70,736 session
- **Test**: Tahmin edilecek session'lar
- **Hedef**: `session_value` (MSE metriği ile değerlendirme)

### 🔍 Veri Yapısı
- `event_type`: VIEW, ADD_CART, BUY, REMOVE_CART
- `product_id`: Ürün ID'si
- `category_id`: Kategori ID'si
- `user_id`: Kullanıcı ID'si
- `user_session`: Session ID'si
- `session_value`: Seans değeri (hedef değişken)

## 🏗️ Proje Yapısı

```
datathon-2025/
├── src/                    # Kaynak kod
│   ├── config.py          # Konfigürasyon
│   ├── data/              # Veri yükleme
│   │   └── data_loader.py
│   ├── features/          # Feature engineering
│   │   └── session_aggregator.py
│   ├── models/            # Model eğitimi
│   │   └── model_trainer.py
│   └── main_pipeline.py   # Ana pipeline
├── notebooks/             # Jupyter notebook'lar
├── results/               # Sonuçlar ve modeller
├── requirements.txt       # Gereksinimler
└── README.md             # Bu dosya
```

## 🚀 Kurulum

### 1. Repository'yi klonlayın
```bash
git clone <repository-url>
cd datathon-2025
```

### 2. Virtual environment oluşturun
```bash
python -m venv datathon_env
source datathon_env/bin/activate  # Linux/Mac
# veya
datathon_env\Scripts\activate     # Windows
```

### 3. Gereksinimleri yükleyin
```bash
pip install -r requirements.txt
```

## 📋 Kullanım

### 🎯 Hızlı Başlangıç

```python
from src.main_pipeline import DatathonPipeline

# Pipeline'ı başlat
pipeline = DatathonPipeline()

# Tüm pipeline'ı çalıştır
results = pipeline.run_full_pipeline()
```

### 🔧 Adım Adım Çalıştırma

```python
# 1. Veri yükleme
data = pipeline.run_data_loading()

# 2. Feature engineering
features = pipeline.run_feature_engineering(data['train'], data['test'])

# 3. Model eğitimi
training_results = pipeline.run_model_training()

# 4. Tahmin
submission = pipeline.run_prediction()
```

## 🧩 Feature Engineering

### 📊 Session Bazında Birleştirme
- **141,219 event** → **70,736 session**
- Her session için **50+ feature**

### 🎯 Feature Kategorileri

#### **Event Bazlı**
- `total_events`: Session'daki toplam event sayısı
- `view_count`, `add_cart_count`, `purchase_count`
- `view_to_cart_ratio`, `cart_to_purchase_ratio`
- `is_purchase_session`: Satın alma var mı?

#### **Duplicate & Outlier**
- `is_duplicate`: Session'da duplicate var mı?
- `is_outlier`: Session outlier mı?
- `duplicate_product_ratio`: Duplicate ürün oranı

#### **Zaman Bazlı**
- `session_duration`: Session süresi (dakika)
- `hour_of_day`: En çok event olan saat
- `day_of_week`: En çok event olan gün
- `is_weekend`: Hafta sonu mu?

#### **Kullanıcı Bazlı**
- `user_total_sessions`: Kullanıcının toplam session sayısı
- `user_avg_session_value`: Geçmiş session ortalaması
- `user_purchase_ratio`: Satın alma oranı

## 🤖 Modelleme

### 🎯 Modeller
1. **Baseline**: Ridge, Lasso, Random Forest
2. **Advanced**: LightGBM, XGBoost
3. **Ensemble**: Weighted blending

### 📏 Değerlendirme
- **Metrik**: MSE + RMSE
- **Cross-validation**: TimeSeriesSplit (5-fold)
- **Split Stratejisi**: Time-based (ilk 80% → son 20%)

### 🔄 Outlier Handling
- **Normal session'lar**: Ana model
- **Outlier session'lar**: Ayrı model
- **Ensemble**: İki modeli birleştir

## 📁 Çıktılar

### 💾 Kaydedilen Dosyalar
- `results/features/`: Train ve test feature'ları
- `results/models/`: Eğitilmiş modeller
- `results/submission.csv`: Final tahminler
- `results/feature_importance.csv`: Feature importance

### 📊 Sonuç Analizi
- Model performansları (MSE, RMSE)
- Feature importance ranking
- Cross-validation skorları
- Ensemble performansı

## 🧪 Test Etme

### 🔍 Modül Testleri
```bash
# Data loader test
python -m src.data.data_loader

# Feature engineering test
python -m src.features.session_aggregator

# Model training test
python -m src.models.model_trainer

# Full pipeline test
python -m src.main_pipeline
```

### 📊 Veri Kontrolü
```python
from src.data.data_loader import DataLoader

loader = DataLoader()
train_df, test_df, sample_submission = loader.load_all_data()

# Veri bilgilerini görüntüle
train_info = loader.get_data_info(train_df)
print(train_info)
```

## ⚙️ Konfigürasyon

### 🔧 Özelleştirilebilir Parametreler
- `FEATURE_ENGINEERING_PARAMS`: Feature oluşturma parametreleri
- `MODEL_PARAMS`: Model hiperparametreleri
- `CV_PARAMS`: Cross-validation parametreleri
- `PREPROCESSING_PARAMS`: Veri ön işleme parametreleri

### 🎯 Örnek Konfigürasyon
```python
from src.config import FEATURE_ENGINEERING_PARAMS

# Outlier threshold'u değiştir
FEATURE_ENGINEERING_PARAMS['outlier_threshold'] = 2.0

# Minimum frekansları ayarla
FEATURE_ENGINEERING_PARAMS['min_category_freq'] = 20
```

## 🚨 Sorun Giderme

### ❌ Yaygın Hatalar

#### **Import Error**
```bash
# PYTHONPATH'i ayarla
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

#### **Memory Error**
```python
# Batch processing kullan
# veya
# Daha az feature ile başla
```

#### **Model Training Error**
```python
# Feature sayısını azalt
# Categorical column'ları kaldır
# Missing value'ları kontrol et
```

## 📈 Performans İyileştirme

### 🚀 Hızlı İpuçları
1. **Feature Selection**: En önemli 20-30 feature'ı kullan
2. **Hyperparameter Tuning**: Optuna veya Optuna kullan
3. **Ensemble**: Farklı model türlerini birleştir
4. **Cross-validation**: Time-based split kullan

### 🔍 Feature Engineering İyileştirmeleri
- Event sequence pattern'leri ekle
- Kullanıcı segmentasyonu yap
- Kategori bazlı oranlar hesapla
- Recency feature'ları ekle

## 🤝 Katkıda Bulunma

### 📝 Geliştirme Süreci
1. Feature branch oluştur
2. Değişiklikleri test et
3. Pull request gönder
4. Code review'ı bekle

### 🧪 Test Etme
- Her yeni feature için test yaz
- Pipeline'ı farklı veri setlerinde test et
- Performance regression'ları kontrol et

## 📞 İletişim

### 👥 Takım
- **Proje**: Datathon 2025
- **Organizasyon**: BTK Akademi
- **Sponsor**: Google & Girişimcilik Vakfı

### 📧 Destek
- GitHub Issues kullan
- Detaylı hata raporları gönder
- Reproducible example'lar ekle

## 📄 Lisans

Bu proje eğitim amaçlı geliştirilmiştir. Ticari kullanım için lütfen iletişime geçin.

---

## 🎉 Başarılar!

Bu pipeline ile Datathon 2025'te başarılar dileriz! 🚀

**Not**: Proje sürekli geliştirilmektedir. Son güncellemeler için repository'yi takip edin.
