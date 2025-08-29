#!/usr/bin/env python3
"""
Final Model Feature Importance Analizi
====================================

Bu script final model'in (ExtraTreesRegressor) feature importance'larını
yüzdelik olarak hesaplar ve .txt dosyasına kaydeder.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
import warnings
warnings.filterwarnings('ignore')

def load_best_features():
    """En iyi features'ı yükle"""
    print("📁 Final model features yükleniyor...")
    
    try:
        train_features = pd.read_csv('train_features.csv')
        test_features = pd.read_csv('test_features.csv')
        
        print(f"✅ Train: {train_features.shape}")
        print(f"✅ Test: {test_features.shape}")
        
        return train_features, test_features
        
    except FileNotFoundError:
        print("❌ train_features.csv veya test_features.csv bulunamadı!")
        return None, None

def prepare_final_data(train_features, test_features):
    """Final model için veri hazırla"""
    print("🔧 Final model için veri hazırlanıyor...")
    
    # Common features seç
    exclude_cols = ['user_session', 'user_id', 'session_value', 'first_event_time', 'last_event_time']
    
    train_cols = set(train_features.columns)
    test_cols = set(test_features.columns)
    common_cols = train_cols.intersection(test_cols)
    
    feature_cols = [col for col in common_cols if col not in exclude_cols]
    feature_cols = [col for col in feature_cols if train_features[col].dtype in ['int64', 'float64']]
    
    X = train_features[feature_cols]
    y = train_features['session_value']
    
    # Missing values check
    if X.isnull().sum().sum() > 0:
        from sklearn.impute import SimpleImputer
        imputer = SimpleImputer(strategy='median')
        X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)
    
    print(f"✅ Features: {len(feature_cols)}")
    print(f"✅ Train samples: {len(X):,}")
    
    return X, y, feature_cols

def calculate_feature_importance(X, y):
    """Final model ile feature importance hesapla"""
    print("🌲 ExtraTreesRegressor ile feature importance hesaplanıyor...")
    
    # Final model - ExtraTreesRegressor Default
    final_model = ExtraTreesRegressor(random_state=42, n_jobs=-1)
    
    # Model'i train et
    final_model.fit(X, y)
    
    # Feature importances al
    importances = final_model.feature_importances_
    
    # Feature importance pairs oluştur
    feature_importance_pairs = []
    for i, feature in enumerate(X.columns):
        importance = importances[i]
        percentage = importance * 100  # Yüzdelik olarak
        feature_importance_pairs.append((feature, importance, percentage))
    
    # Importance'a göre sırala (büyükten küçüğe)
    feature_importance_pairs.sort(key=lambda x: x[1], reverse=True)
    
    print(f"✅ Feature importance hesaplandı!")
    print(f"📊 Total features: {len(feature_importance_pairs)}")
    
    return feature_importance_pairs, final_model

def save_feature_importance_to_txt(feature_importance_pairs):
    """Feature importance'ları .txt dosyasına kaydet"""
    print("📝 Feature importance .txt dosyasına kaydediliyor...")
    
    filename = "final_model_feature_importance.txt"
    
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("DATATHON 2025 - FINAL MODEL FEATURE IMPORTANCE\n")
        f.write("=" * 60 + "\n\n")
        f.write("Model: ExtraTreesRegressor (Default Parameters)\n")
        f.write("Features: User Segmentation Features (61 total)\n")
        f.write("Best MSE: 257.96 (User Segmentation method)\n")
        f.write("Date: " + pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S') + "\n\n")
        
        f.write("FEATURE IMPORTANCE RANKING (by percentage):\n")
        f.write("-" * 60 + "\n\n")
        
        # Total importance check
        total_importance = sum([pair[1] for pair in feature_importance_pairs])
        f.write(f"Total Importance Sum: {total_importance:.6f} (should be ~1.0)\n\n")
        
        # Feature importance listesi
        for rank, (feature, importance, percentage) in enumerate(feature_importance_pairs, 1):
            f.write(f"{rank:2d}. {feature:<40s} | {percentage:6.2f}% | {importance:.6f}\n")
        
        # Kategorik analiz
        f.write("\n" + "=" * 60 + "\n")
        f.write("FEATURE CATEGORIES ANALYSIS:\n")
        f.write("=" * 60 + "\n\n")
        
        # Feature kategorilerini belirle
        categories = {
            'User Level Features': [],
            'Session Level Features': [],
            'Event Count Features': [],
            'Ratio Features': [],
            'Temporal Features': [],
            'Cluster Features': [],
            'RFM Features': [],
            'Other Features': []
        }
        
        for feature, importance, percentage in feature_importance_pairs:
            if feature.startswith('user_'):
                categories['User Level Features'].append((feature, percentage))
            elif 'count_' in feature:
                categories['Event Count Features'].append((feature, percentage))
            elif 'ratio_' in feature:
                categories['Ratio Features'].append((feature, percentage))
            elif any(word in feature for word in ['hour', 'day', 'time', 'duration']):
                categories['Temporal Features'].append((feature, percentage))
            elif 'cluster' in feature:
                categories['Cluster Features'].append((feature, percentage))
            elif any(word in feature for word in ['rfm', 'recency', 'frequency', 'monetary']):
                categories['RFM Features'].append((feature, percentage))
            elif any(word in feature for word in ['total_events', 'unique_', 'session_']):
                categories['Session Level Features'].append((feature, percentage))
            else:
                categories['Other Features'].append((feature, percentage))
        
        # Kategori bazında analiz
        for category, features in categories.items():
            if features:
                total_category_importance = sum([f[1] for f in features])
                f.write(f"\n{category.upper()}:\n")
                f.write(f"Total Category Importance: {total_category_importance:.2f}%\n")
                f.write(f"Number of Features: {len(features)}\n")
                f.write("Features:\n")
                for feature, percentage in features:
                    f.write(f"  - {feature:<35s} : {percentage:6.2f}%\n")
        
        # Top 10 özetleme
        f.write("\n" + "=" * 60 + "\n")
        f.write("TOP 10 MOST IMPORTANT FEATURES SUMMARY:\n")
        f.write("=" * 60 + "\n\n")
        
        top_10 = feature_importance_pairs[:10]
        top_10_total = sum([pair[2] for pair in top_10])
        
        f.write(f"Top 10 Features represent {top_10_total:.2f}% of total importance\n\n")
        
        for rank, (feature, importance, percentage) in enumerate(top_10, 1):
            f.write(f"{rank:2d}. {feature:<35s} : {percentage:6.2f}%\n")
        
        # Bottom 10 da ekle
        f.write("\n" + "-" * 60 + "\n")
        f.write("BOTTOM 10 LEAST IMPORTANT FEATURES:\n")
        f.write("-" * 60 + "\n\n")
        
        bottom_10 = feature_importance_pairs[-10:]
        bottom_10_total = sum([pair[2] for pair in bottom_10])
        
        f.write(f"Bottom 10 Features represent only {bottom_10_total:.2f}% of total importance\n\n")
        
        for rank, (feature, importance, percentage) in enumerate(bottom_10, len(feature_importance_pairs)-9):
            f.write(f"{rank:2d}. {feature:<35s} : {percentage:6.2f}%\n")
    
    print(f"✅ Feature importance saved: {filename}")
    return filename

def display_top_features(feature_importance_pairs, top_n=15):
    """Top N feature'ları konsola yazdır"""
    print(f"\n🏆 TOP {top_n} MOST IMPORTANT FEATURES:")
    print("=" * 70)
    
    for rank, (feature, importance, percentage) in enumerate(feature_importance_pairs[:top_n], 1):
        print(f"{rank:2d}. {feature:<35s} | {percentage:6.2f}% | {importance:.6f}")
    
    # Top N'in toplam importance'ı
    top_n_total = sum([pair[2] for pair in feature_importance_pairs[:top_n]])
    print(f"\nTop {top_n} features toplam: {top_n_total:.2f}% importance")

def main():
    """Ana fonksiyon"""
    print("🚀 Final Model Feature Importance Analysis")
    print("=" * 70)
    
    # Features'ları yükle
    train_features, test_features = load_best_features()
    if train_features is None:
        return
    
    # Veri hazırla
    X, y, feature_cols = prepare_final_data(train_features, test_features)
    
    # Feature importance hesapla
    feature_importance_pairs, final_model = calculate_feature_importance(X, y)
    
    # .txt dosyasına kaydet
    filename = save_feature_importance_to_txt(feature_importance_pairs)
    
    # Top features'ları göster
    display_top_features(feature_importance_pairs, top_n=15)
    
    print(f"\n✅ Analiz tamamlandı!")
    print(f"📁 Dosya: {filename}")
    print(f"📊 Total features analyzed: {len(feature_importance_pairs)}")
    print(f"🌲 Model: ExtraTreesRegressor (Final Model)")

if __name__ == "__main__":
    main()
