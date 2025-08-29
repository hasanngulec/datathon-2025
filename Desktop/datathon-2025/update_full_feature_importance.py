#!/usr/bin/env python3
"""
Complete User Segmentation Feature Importance
===========================================

Bu script User Segmentation methodundaki TÜM features'ların
importance'larını hesaplar ve final_model_feature_importance.txt'i günceller.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
import warnings
warnings.filterwarnings('ignore')

def load_user_segmentation_features():
    """User Segmentation features'ını yükle"""
    print("📁 User Segmentation features yükleniyor...")
    
    try:
        train_features = pd.read_csv('train_features.csv')
        test_features = pd.read_csv('test_features.csv')
        
        print(f"✅ Train: {train_features.shape}")
        print(f"✅ Test: {test_features.shape}")
        
        return train_features, test_features
        
    except FileNotFoundError:
        print("❌ train_features.csv bulunamadı!")
        return None, None

def prepare_all_features(train_features):
    """TÜM features'ları hazırla (User Segmentation'daki tam set)"""
    print("🔧 TÜM User Segmentation features hazırlanıyor...")
    
    # Exclude sadece meta columns
    exclude_cols = ['user_session', 'user_id', 'first_event_time', 'last_event_time']
    
    # Tüm feature columns (session_value hariç target için)
    all_feature_cols = [col for col in train_features.columns if col not in exclude_cols and col != 'session_value']
    
    # Sadece numeric features seç
    numeric_feature_cols = []
    for col in all_feature_cols:
        if train_features[col].dtype in ['int64', 'float64', 'bool']:
            numeric_feature_cols.append(col)
        elif train_features[col].dtype == 'object':
            # Check if it's actually numeric (encoded as string)
            try:
                pd.to_numeric(train_features[col].head())
                numeric_feature_cols.append(col)
            except:
                print(f"   ⚠️ Skipping non-numeric feature: {col}")
    
    X = train_features[numeric_feature_cols]
    y = train_features['session_value']
    
    # Missing values check ve fix
    if X.isnull().sum().sum() > 0:
        print("🔧 Missing values detected, filling with median...")
        from sklearn.impute import SimpleImputer
        imputer = SimpleImputer(strategy='median')
        X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)
    
    print(f"✅ Total features in User Segmentation: {len(numeric_feature_cols)}")
    print(f"✅ Train samples: {len(X):,}")
    
    return X, y, numeric_feature_cols

def calculate_complete_feature_importance(X, y):
    """TÜM features için feature importance hesapla"""
    print("🌲 ExtraTreesRegressor ile TÜM features importance hesaplanıyor...")
    
    # User Segmentation'da kullanılan ExtraTreesRegressor
    model = ExtraTreesRegressor(random_state=42, n_jobs=-1)
    
    # Model'i train et
    model.fit(X, y)
    
    # Feature importances al
    importances = model.feature_importances_
    
    # Feature importance pairs oluştur
    feature_importance_pairs = []
    for i, feature in enumerate(X.columns):
        importance = importances[i]
        percentage = importance * 100  # Yüzdelik olarak
        feature_importance_pairs.append((feature, importance, percentage))
    
    # Importance'a göre sırala (büyükten küçüğe)
    feature_importance_pairs.sort(key=lambda x: x[1], reverse=True)
    
    print(f"✅ TÜM features importance hesaplandı!")
    print(f"📊 Total features: {len(feature_importance_pairs)}")
    
    return feature_importance_pairs, model

def create_detailed_feature_categories(feature_importance_pairs):
    """Detaylı feature kategorilerini oluştur"""
    print("📊 Detaylı feature categories oluşturuluyor...")
    
    categories = {
        'User Aggregation Features': [],
        'Session Level Features': [],
        'Event Count Features': [],
        'Event Ratio Features': [],
        'Temporal Features': [],
        'Clustering Features': [],
        'RFM Features': [],
        'User Behavior Features': [],
        'Conversion Funnel Features': [],
        'Product/Category Features': [],
        'Boolean Indicator Features': [],
        'Sequence Features': [],
        'Other Features': []
    }
    
    for feature, importance, percentage in feature_importance_pairs:
        feature_lower = feature.lower()
        
        # User aggregation features
        if feature.startswith('user_') and any(word in feature_lower for word in ['avg', 'std', 'min', 'max', 'total', 'sum']):
            categories['User Aggregation Features'].append((feature, percentage, importance))
        
        # Clustering features
        elif any(word in feature_lower for word in ['cluster', 'centroid', 'distance']):
            categories['Clustering Features'].append((feature, percentage, importance))
        
        # RFM features
        elif any(word in feature_lower for word in ['rfm', 'recency', 'frequency', 'monetary']):
            categories['RFM Features'].append((feature, percentage, importance))
        
        # User behavior features
        elif feature.startswith('user_') and any(word in feature_lower for word in ['is_', 'behavior', 'tier', 'lifecycle']):
            categories['User Behavior Features'].append((feature, percentage, importance))
        
        # User level features (remaining)
        elif feature.startswith('user_'):
            categories['User Aggregation Features'].append((feature, percentage, importance))
        
        # Event count features
        elif feature.startswith('count_'):
            categories['Event Count Features'].append((feature, percentage, importance))
        
        # Ratio features
        elif feature.startswith('ratio_'):
            categories['Event Ratio Features'].append((feature, percentage, importance))
        
        # Boolean indicator features
        elif feature.startswith('has_') or feature.startswith('is_'):
            categories['Boolean Indicator Features'].append((feature, percentage, importance))
        
        # Temporal features
        elif any(word in feature_lower for word in ['hour', 'day', 'time', 'duration', 'weekend', 'business', 'peak']):
            categories['Temporal Features'].append((feature, percentage, importance))
        
        # Conversion funnel features
        elif any(word in feature_lower for word in ['completed', 'funnel', 'conversion', 'cart_to_buy', 'view_to_cart']):
            categories['Conversion Funnel Features'].append((feature, percentage, importance))
        
        # Product/Category features
        elif any(word in feature_lower for word in ['product', 'category', 'unique_products', 'unique_categories']):
            categories['Product/Category Features'].append((feature, percentage, importance))
        
        # Sequence features
        elif any(word in feature_lower for word in ['sequence', 'transition', 'length', 'event_count_check']):
            categories['Sequence Features'].append((feature, percentage, importance))
        
        # Session level features
        elif any(word in feature_lower for word in ['total_events', 'unique_event', 'session_']):
            categories['Session Level Features'].append((feature, percentage, importance))
        
        # Other features
        else:
            categories['Other Features'].append((feature, percentage, importance))
    
    # Remove empty categories
    categories = {k: v for k, v in categories.items() if v}
    
    return categories

def update_feature_importance_file(feature_importance_pairs, categories):
    """final_model_feature_importance.txt dosyasını güncelle"""
    print("📝 final_model_feature_importance.txt güncelleniyor...")
    
    filename = "final_model_feature_importance.txt"
    
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("DATATHON 2025 - COMPLETE USER SEGMENTATION FEATURE IMPORTANCE\n")
        f.write("=" * 80 + "\n\n")
        f.write("Model: ExtraTreesRegressor (Default Parameters)\n")
        f.write("Method: User Segmentation Features (Complete Set)\n")
        f.write("Best MSE: 257.96 (User Segmentation method)\n")
        f.write("Date: " + pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S') + "\n")
        f.write(f"Total Features: {len(feature_importance_pairs)}\n\n")
        
        f.write("COMPLETE FEATURE IMPORTANCE RANKING (by percentage):\n")
        f.write("-" * 80 + "\n\n")
        
        # Total importance check
        total_importance = sum([pair[1] for pair in feature_importance_pairs])
        f.write(f"Total Importance Sum: {total_importance:.6f} (should be ~1.0)\n\n")
        
        # Complete feature importance listesi
        for rank, (feature, importance, percentage) in enumerate(feature_importance_pairs, 1):
            f.write(f"{rank:3d}. {feature:<45s} | {percentage:7.3f}% | {importance:.6f}\n")
        
        # Kategorik analiz
        f.write("\n" + "=" * 80 + "\n")
        f.write("DETAILED FEATURE CATEGORIES ANALYSIS:\n")
        f.write("=" * 80 + "\n\n")
        
        # Sort categories by total importance
        category_totals = []
        for category, features in categories.items():
            total_category_importance = sum([f[1] for f in features])
            category_totals.append((category, total_category_importance, features))
        
        category_totals.sort(key=lambda x: x[1], reverse=True)
        
        # Kategori bazında analiz
        for category, total_importance, features in category_totals:
            f.write(f"\n{category.upper()}:\n")
            f.write(f"Total Category Importance: {total_importance:.2f}%\n")
            f.write(f"Number of Features: {len(features)}\n")
            f.write("Features (sorted by importance):\n")
            
            # Sort features within category by importance
            features_sorted = sorted(features, key=lambda x: x[1], reverse=True)
            
            for feature, percentage, importance in features_sorted:
                f.write(f"  - {feature:<40s} : {percentage:7.3f}% | {importance:.6f}\n")
        
        # Top features summary
        f.write("\n" + "=" * 80 + "\n")
        f.write("TOP FEATURES SUMMARY:\n")
        f.write("=" * 80 + "\n\n")
        
        # Top 15
        top_15 = feature_importance_pairs[:15]
        top_15_total = sum([pair[2] for pair in top_15])
        
        f.write(f"TOP 15 FEATURES (represent {top_15_total:.2f}% of total importance):\n\n")
        
        for rank, (feature, importance, percentage) in enumerate(top_15, 1):
            f.write(f"{rank:2d}. {feature:<40s} : {percentage:7.3f}%\n")
        
        # Top 30
        if len(feature_importance_pairs) > 15:
            top_30 = feature_importance_pairs[:30]
            top_30_total = sum([pair[2] for pair in top_30])
            
            f.write(f"\nTOP 30 FEATURES (represent {top_30_total:.2f}% of total importance):\n\n")
            
            for rank, (feature, importance, percentage) in enumerate(top_30[15:], 16):
                f.write(f"{rank:2d}. {feature:<40s} : {percentage:7.3f}%\n")
        
        # Bottom features
        f.write("\n" + "-" * 80 + "\n")
        f.write("LEAST IMPORTANT FEATURES:\n")
        f.write("-" * 80 + "\n\n")
        
        bottom_15 = feature_importance_pairs[-15:]
        bottom_15_total = sum([pair[2] for pair in bottom_15])
        
        f.write(f"BOTTOM 15 FEATURES (represent only {bottom_15_total:.3f}% of total importance):\n\n")
        
        start_rank = len(feature_importance_pairs) - 14
        for rank, (feature, importance, percentage) in enumerate(bottom_15, start_rank):
            f.write(f"{rank:3d}. {feature:<40s} : {percentage:7.3f}%\n")
        
        # Feature statistics
        f.write("\n" + "=" * 80 + "\n")
        f.write("FEATURE IMPORTANCE STATISTICS:\n")
        f.write("=" * 80 + "\n\n")
        
        percentages = [pair[2] for pair in feature_importance_pairs]
        
        f.write(f"Total Features: {len(feature_importance_pairs)}\n")
        f.write(f"Mean Importance: {np.mean(percentages):.3f}%\n")
        f.write(f"Median Importance: {np.median(percentages):.3f}%\n")
        f.write(f"Max Importance: {np.max(percentages):.3f}% ({feature_importance_pairs[0][0]})\n")
        f.write(f"Min Importance: {np.min(percentages):.3f}% ({feature_importance_pairs[-1][0]})\n")
        f.write(f"Standard Deviation: {np.std(percentages):.3f}%\n\n")
        
        # Percentile analysis
        f.write("IMPORTANCE DISTRIBUTION:\n")
        percentiles = [90, 75, 50, 25, 10, 5, 1]
        for p in percentiles:
            threshold = np.percentile(percentages, p)
            count = sum(1 for pct in percentages if pct >= threshold)
            f.write(f"  Top {100-p:2d}% of features (>= {threshold:.3f}%): {count:3d} features\n")
    
    print(f"✅ Complete feature importance saved: {filename}")
    return filename

def display_summary(feature_importance_pairs, categories):
    """Özet bilgileri konsola yazdır"""
    print(f"\n🏆 COMPLETE USER SEGMENTATION FEATURE IMPORTANCE SUMMARY")
    print("=" * 80)
    
    print(f"📊 Total Features: {len(feature_importance_pairs)}")
    print(f"📊 Total Categories: {len(categories)}")
    
    # Top 10
    print(f"\n🥇 TOP 10 MOST IMPORTANT FEATURES:")
    for rank, (feature, importance, percentage) in enumerate(feature_importance_pairs[:10], 1):
        print(f"{rank:2d}. {feature:<35s} | {percentage:6.2f}%")
    
    # Category summary
    print(f"\n📂 CATEGORY IMPORTANCE SUMMARY:")
    category_totals = []
    for category, features in categories.items():
        total_importance = sum([f[1] for f in features])
        category_totals.append((category, total_importance, len(features)))
    
    category_totals.sort(key=lambda x: x[1], reverse=True)
    
    for category, total_importance, feature_count in category_totals[:8]:
        print(f"   {category:<35s}: {total_importance:6.2f}% ({feature_count:2d} features)")

def main():
    """Ana fonksiyon"""
    print("🚀 Complete User Segmentation Feature Importance Analysis")
    print("=" * 80)
    
    # Features'ları yükle
    train_features, test_features = load_user_segmentation_features()
    if train_features is None:
        return
    
    # TÜM features'ı hazırla
    X, y, feature_cols = prepare_all_features(train_features)
    
    # TÜM features için importance hesapla
    feature_importance_pairs, model = calculate_complete_feature_importance(X, y)
    
    # Detaylı kategoriler oluştur
    categories = create_detailed_feature_categories(feature_importance_pairs)
    
    # Dosyayı güncelle
    filename = update_feature_importance_file(feature_importance_pairs, categories)
    
    # Özet göster
    display_summary(feature_importance_pairs, categories)
    
    print(f"\n✅ Complete analysis tamamlandı!")
    print(f"📁 Updated file: {filename}")
    print(f"📊 Total features analyzed: {len(feature_importance_pairs)}")
    print(f"🌲 Model: ExtraTreesRegressor (User Segmentation method)")
    print(f"🎯 Best MSE: 257.96 (User Segmentation)")

if __name__ == "__main__":
    main()
