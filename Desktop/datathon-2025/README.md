# 🏆 Datathon 2025 - E-commerce Session Value Prediction

**E-commerce kullanıcı davranışlarından session değeri tahmini yapan kapsamlı makine öğrenmesi projesi.**

## 📊 Proje Özeti

Bu proje, e-commerce platformunda kullanıcı session verilerini analiz ederek `session_value` (session değeri) tahmin etmeyi amaçlamaktadır. **Mean Squared Error (MSE)** metriği kullanılarak en iyi performans hedeflenmiştir.

### 🎯 Ana Hedef
- **En düşük MSE değeri** elde etmek
- **Overfitting'i kontrol** etmek
- **Domain-driven feature engineering** ile başarı sağlamak

## 📈 Başarı Hikayesi

### 🏅 **En İyi Sonuç: MSE = 257.96**
- **Method**: User Segmentation Features + ExtraTreesRegressor
- **Features**: 61 comprehensively engineered features
- **Key Insight**: Domain knowledge > Complex algorithms

### 📊 **Performance Journey**
| Week | Method | Best MSE | Improvement |
|------|--------|----------|-------------|
| Week 1 | Baseline (RandomForest) | 423.47 | - |
| Week 2 | User Segmentation | **257.96** | **🏆 -39.1%** |
| Week 2 | Advanced Methods | 257.96+ | **Failed to beat baseline** |

## 🛠️ Metodoloji

### **Week 1: Foundation & EDA**
```
📊 Data Loading & Quality → 📈 Session Analysis → 🎯 Event Analysis 
→ 👥 User Behavior → ⏰ Temporal Analysis → 🔧 Basic Features → 🤖 Baseline Model
```

### **Week 2: Advanced Optimization**
```
✅ Validation Strategy → 🔄 Target Transformation → 🔗 Interaction Features 
→ 📝 Advanced Sequences → 👥 User Segmentation → ⏰ Temporal Enhancement 
→ 🎛️ Hyperparameter Tuning → 🤝 Ensemble Methods → 🚀 Advanced Models 
→ 📚 Model Stacking → 🎯 Feature Selection → 🏁 Final Optimization
```

## 💾 Dataset Yapısı

### **📁 Input Files**
- `train.csv`: 141,219 events, 70,736 sessions 
- `test.csv`: 62,951 events, 30,789 sessions
- `sample_submission.csv`: Submission format

### **📋 Columns**
```python
['user_session', 'user_id', 'event_type', 'product_id', 'category_id', 'event_time', 'session_value']
```

### **🎪 Event Types**
- `VIEW`: Ürün görüntüleme  
- `ADD_CART`: Sepete ekleme
- `REMOVE_CART`: Sepetten çıkarma
- `BUY`: Satın alma ⭐

## 🔧 Feature Engineering

### **🏆 User Segmentation Features (Best Performer)**
```python
# User Aggregations (35%+ importance)
user_max_session_value, user_avg_session_value, user_min_session_value

# Purchase Behavior (46.76% importance) 
has_buy, count_buy

# User Lifecycle
user_session_count, user_total_events, user_activity_span

# RFM Analysis
user_recency_score, user_frequency_score, user_monetary_score

# K-Means Clustering
user_cluster (4 clusters based on behavior)
```

### **📊 Session-Level Features**
```python
# Event Aggregations
total_events, unique_products, unique_categories

# Event Type Counts  
count_view, count_add_cart, count_remove_cart, count_buy

# Event Type Indicators
has_view, has_add_cart, has_remove_cart, has_buy

# Temporal Features
hour, day_of_week, is_weekend, session_duration
```

### **🔗 Advanced Features (Tested)**
- **Interaction Features**: Polynomial combinations
- **Sequence Features**: N-grams, Markov chains, pattern analysis
- **Temporal Enhancement**: Cyclical features, business hours
- **Target Transformation**: Log1p normalization

## 🤖 Model Development

### **🏅 Final Champion Model**
```python
ExtraTreesRegressor(
    random_state=42,
    n_estimators=100  # Default parameters
)
```

### **📊 Model Performance Comparison**
| Model | MSE | Status |
|-------|-----|--------|
| **ExtraTreesRegressor** (User Seg.) | **257.96** | 🏆 **Champion** |
| RandomForest (User Seg.) | 258.45 | 🥈 |
| XGBoost (Tuned) | 275.32+ | ❌ |
| LightGBM (Tuned) | 280.15+ | ❌ |
| CatBoost (Tuned) | 285.67+ | ❌ |
| Stacking Ensemble | 260.18+ | ❌ |
| Ridge (Target Transform) | 445.32+ | ❌ |

### **💡 Key Insight: Simple > Complex**
- **Default ExtraTreesRegressor** beat all tuned advanced models
- **Domain-driven features** more impactful than complex algorithms
- **User behavior understanding** > Model complexity

## 📊 Feature Importance Analysis

### **🎯 Top Features (86%+ Total Importance)**
```
1. has_buy                    : 46.76%  ⭐ Purchase indicator
2. user_max_session_value     : 20.95%  💰 User spending pattern  
3. user_avg_session_value     : 10.12%  📊 User average behavior
4. user_min_session_value     :  4.92%  📉 User minimum behavior
5. count_buy                  :  4.27%  🛒 Purchase frequency
```

### **📈 Feature Categories**
- **Purchase Features**: 51.03% total importance
- **User Aggregations**: 35.99% total importance  
- **Session Basics**: 8.45% total importance
- **Temporal**: 2.89% total importance
- **Others**: 1.64% total importance

## 🗂️ Proje Yapısı

```
datathon-2025/
├── 📁 datasets/              # Raw data files
│   ├── train.csv
│   ├── test.csv  
│   └── sample_submission.csv
├── 📁 week1/                 # Week 1 analysis & baseline
│   ├── step_*.py            # EDA & feature engineering steps
│   └── 📊 graphs/           # Visualization outputs
├── 📁 week2/                 # Week 2 advanced methods
│   ├── step_w2_*.py         # Advanced optimization steps
│   └── 📁 datasets/         # Generated feature sets & results
├── 📄 FINAL_SUBMISSION_extratrees_default.csv  # Best submission
├── 📄 final_model_feature_importance.txt       # Feature analysis
├── 📄 yapilacaklar.txt      # Turkish project roadmap
├── 📄 yarisma.txt           # Competition description
└── 📄 sonuclar.txt          # Results summary
```

## 🚀 Çalıştırma Talimatları

### **1. Environment Setup**
```bash
# Virtual environment oluştur
python -m venv datathon_venv
source datathon_venv/bin/activate  # Linux/Mac
# datathon_venv\Scripts\activate   # Windows

# Dependencies yükle  
pip install pandas numpy scikit-learn matplotlib seaborn plotly
pip install xgboost lightgbm catboost scipy
```

### **2. Week 1 Analysis**
```bash
cd week1/
python step_1_setup_environment.py    # Environment check
python step_2_data_loading.py         # Data loading & inspection
python step_3_data_quality.py         # Data quality analysis
# ... diğer step'ler
python step_9_baseline_model.py       # Baseline model results
```

### **3. Week 2 Optimization** 
```bash
cd week2/
python step_w2_5_user_segmentation.py  # 🏆 Best method
python step_w2_12_final_optimization.py # Final comparison
```

### **4. Feature Importance Analysis**
```bash
python update_full_feature_importance.py  # Complete feature analysis
```

## 📊 Results & Insights

### **🎯 Ana Bulgular**
1. **User-level features** en güçlü predictors
2. **Purchase behavior** (`has_buy`, `count_buy`) kritik
3. **User aggregations** (`max`, `avg`, `min`) highly predictive
4. **Advanced algorithms** failed to beat simple trees with good features
5. **Domain knowledge** > Technical complexity

### **🔍 Model Selection Insights**
- **ExtraTreesRegressor**: Best performer (257.96 MSE)
- **RandomForest**: Close second (258.45 MSE)  
- **Gradient Boosting**: Overfitting despite tuning
- **Linear Models**: Poor fit for this problem
- **Ensemble Methods**: No improvement over single model

### **⚠️ Overfitting Control**
- **Time-based validation** implemented
- **Cross-validation** with StratifiedKFold
- **Simple models** preferred over complex
- **Feature selection** tested but didn't improve
- **Regularization** applied in advanced models

## 🏆 Competition Strategy

### **✅ Başarılı Yaklaşımlar**
- **Domain-driven feature engineering**
- **User behavior understanding**  
- **Comprehensive EDA before modeling**
- **Simple models with good features**
- **Iterative improvement approach**

### **❌ Başarısız Yaklaşımlar**  
- **Complex model architectures**
- **Extensive hyperparameter tuning**
- **Feature interaction complexity**
- **Advanced ensemble methods**
- **Target transformations**

## 📝 Conclusions

Bu proje, **feature engineering'in model complexity'den daha önemli** olduğunu göstermektedir. En basit ExtraTreesRegressor modeli, doğru feature'lar ile en gelişmiş gradient boosting algoritmalarını geçmiştir.

### **🎯 Key Takeaways**
1. **Domain knowledge** her zaman technical complexity'i yener
2. **User behavior patterns** en güçlü predictive signals
3. **Simple models** doğru features ile superior performance  
4. **Comprehensive EDA** feature engineering'e rehberlik eder
5. **Iterative approach** en iyi results verir

---

**💻 Developed by:** [Hasan Tahsin Güleç](https://github.com/hasangulec)  
**📧 Contact:** hasantahsingulec@gmail.com  
**🏆 Achievement:** MSE = 257.96 (E-commerce Session Value Prediction)  
**📅 Date:** January 2025
