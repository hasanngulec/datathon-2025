#!/usr/bin/env python3
"""
Datathon 2025 - Adım 8: Temel Özellik Mühendisliği
=================================================

Bu script EDA analizlerinden öğrenilen insights'ları kullanarak
temel feature engineering yapar:
- Session level aggregations
- Temporal features
- Event pattern features
- User behavior features
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings
warnings.filterwarnings('ignore')

def load_data():
    """Train ve test veri setlerini yükler"""
    print("📁 Veri setleri yükleniyor...")
    
    try:
        train_df = pd.read_csv('datasets/train.csv')
        test_df = pd.read_csv('datasets/test.csv')
        
        # Datetime conversion
        train_df['event_time'] = pd.to_datetime(train_df['event_time'])
        test_df['event_time'] = pd.to_datetime(test_df['event_time'])
        
        print("✅ Train ve test veri setleri başarıyla yüklendi!")
        print(f"   Train: {len(train_df):,} rows")
        print(f"   Test:  {len(test_df):,} rows")
        
        return train_df, test_df
        
    except Exception as e:
        print(f"❌ Veri yükleme hatası: {e}")
        return None, None

def extract_temporal_features(df):
    """Temporal features çıkarır"""
    print("\n⏰ TEMPORAL FEATURES EXTRACTION")
    print("=" * 50)
    
    # Temel zaman features
    df['hour'] = df['event_time'].dt.hour
    df['day_of_week'] = df['event_time'].dt.dayofweek
    df['day_name'] = df['event_time'].dt.day_name()
    df['is_weekend'] = df['day_of_week'].isin([5, 6])
    df['month'] = df['event_time'].dt.month
    df['day_of_month'] = df['event_time'].dt.day
    
    # Günün zamanı kategorileri
    def time_of_day(hour):
        if 6 <= hour < 12:
            return 'morning'
        elif 12 <= hour < 18:
            return 'afternoon'
        elif 18 <= hour < 24:
            return 'evening'
        else:
            return 'night'
    
    df['time_of_day'] = df['hour'].apply(time_of_day)
    
    # İş saatleri
    df['is_business_hours'] = (df['hour'] >= 9) & (df['hour'] <= 17)
    
    # Peak hours (temporal analysis'ten)
    df['is_peak_hour'] = df['hour'].isin([18, 19])  # En yoğun saatler
    df['is_low_hour'] = df['hour'].isin([0, 1, 2, 3, 4, 5])  # En sakin saatler
    
    # Buy event'ların sabah peak'i
    df['is_buy_peak_hour'] = df['hour'].isin([9, 10, 11])
    
    print(f"✅ {len([col for col in df.columns if col not in ['event_time', 'event_type', 'product_id', 'category_id', 'user_id', 'user_session', 'session_value']])} temporal features oluşturuldu")
    
    return df

def create_session_features(df, is_train=True):
    """Session level features oluşturur"""
    print(f"\n🔧 SESSION LEVEL FEATURES ({'TRAIN' if is_train else 'TEST'})")
    print("=" * 50)
    
    # Session başına temel istatistikler
    agg_dict = {
        # Event counts
        'event_type': ['count', lambda x: len(x.unique())],
        'product_id': ['nunique'],
        'category_id': ['nunique'],
        'user_id': 'first',
        
        # Temporal features
        'event_time': ['min', 'max', 'count'],
        'hour': ['min', 'max', 'nunique', 'mean'],
        'day_of_week': 'first',
        'is_weekend': 'first',
        'time_of_day': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else x.iloc[0],
        'is_business_hours': 'mean',
        'is_peak_hour': 'mean',
        'is_buy_peak_hour': 'mean'
    }
    
    # Session value'yu sadece train için ekle
    if is_train and 'session_value' in df.columns:
        agg_dict['session_value'] = 'first'
    
    session_features = df.groupby('user_session').agg(agg_dict).reset_index()
    
    # Kolon isimlerini düzelt
    base_columns = ['user_session', 'total_events', 'unique_event_types', 'unique_products', 
                   'unique_categories', 'user_id', 'first_event_time', 'last_event_time', 
                   'event_count_check', 'hour_min', 'hour_max', 'hour_span', 'hour_mean',
                   'day_of_week', 'is_weekend', 'dominant_time_of_day', 'business_hours_ratio',
                   'peak_hours_ratio', 'buy_peak_hours_ratio']
    
    if is_train and 'session_value' in df.columns:
        base_columns.append('session_value')
    
    session_features.columns = base_columns
    
    # Session duration hesapla (dakika)
    session_features['session_duration_minutes'] = (
        session_features['last_event_time'] - session_features['first_event_time']
    ).dt.total_seconds() / 60
    
    # Event type counts (her bir event type için)
    event_counts = df.groupby(['user_session', 'event_type']).size().unstack(fill_value=0)
    event_counts.columns = [f'count_{col.lower()}' for col in event_counts.columns]
    
    # Event type ratios
    total_events = event_counts.sum(axis=1)
    for col in event_counts.columns:
        event_counts[f'ratio_{col.split("_")[1]}'] = event_counts[col] / total_events
    
    # Session features ile event counts'u birleştir
    session_features = session_features.merge(event_counts, left_on='user_session', right_index=True, how='left')
    
    # Event sequence features
    event_sequences = df.groupby('user_session')['event_type'].apply(lambda x: ' -> '.join(x)).reset_index()
    event_sequences.columns = ['user_session', 'event_sequence']
    
    # Sequence complexity features
    event_sequences['sequence_length'] = event_sequences['event_sequence'].str.count(' -> ') + 1
    event_sequences['unique_transitions'] = event_sequences['event_sequence'].str.count(' -> ') + 1
    
    # Conversion features
    event_sequences['has_view'] = event_sequences['event_sequence'].str.contains('VIEW')
    event_sequences['has_add_cart'] = event_sequences['event_sequence'].str.contains('ADD_CART')
    event_sequences['has_buy'] = event_sequences['event_sequence'].str.contains('BUY')
    event_sequences['has_remove_cart'] = event_sequences['event_sequence'].str.contains('REMOVE_CART')
    
    # Funnel completion
    event_sequences['completed_view_to_cart'] = event_sequences['has_view'] & event_sequences['has_add_cart']
    event_sequences['completed_cart_to_buy'] = event_sequences['has_add_cart'] & event_sequences['has_buy']
    event_sequences['completed_full_funnel'] = event_sequences['has_view'] & event_sequences['has_add_cart'] & event_sequences['has_buy']
    
    # Common patterns
    event_sequences['is_single_view'] = event_sequences['event_sequence'] == 'VIEW'
    event_sequences['is_single_add_cart'] = event_sequences['event_sequence'] == 'ADD_CART'
    event_sequences['is_single_buy'] = event_sequences['event_sequence'] == 'BUY'
    event_sequences['is_view_only'] = event_sequences['event_sequence'].str.contains('^VIEW( -> VIEW)*$')
    
    # Session features ile sequence features'ı birleştir
    session_features = session_features.merge(event_sequences.drop('event_sequence', axis=1), on='user_session', how='left')
    
    print(f"✅ {len(session_features)} sessions için features oluşturuldu")
    print(f"✅ Toplam feature sayısı: {len(session_features.columns) - 1}")  # user_session hariç
    
    return session_features

def create_user_features(df, session_features):
    """User level features oluşturur"""
    print(f"\n👤 USER LEVEL FEATURES")
    print("=" * 50)
    
    # User başına istatistikler
    user_features = df.groupby('user_id').agg({
        'user_session': 'nunique',
        'event_type': 'count',
        'product_id': 'nunique',
        'category_id': 'nunique',
        'event_time': ['min', 'max']
    }).reset_index()
    
    user_features.columns = ['user_id', 'user_total_sessions', 'user_total_events', 
                            'user_unique_products', 'user_unique_categories', 
                            'user_first_event', 'user_last_event']
    
    # User activity span
    user_features['user_activity_span_days'] = (
        user_features['user_last_event'] - user_features['user_first_event']
    ).dt.days + 1
    
    # User averages
    user_features['user_events_per_session'] = user_features['user_total_events'] / user_features['user_total_sessions']
    user_features['user_products_per_session'] = user_features['user_unique_products'] / user_features['user_total_sessions']
    
    # User session value stats (sadece train için)
    if 'session_value' in session_features.columns:
        user_session_stats = session_features.groupby('user_id')['session_value'].agg([
            'mean', 'std', 'min', 'max', 'sum'
        ]).reset_index()
        user_session_stats.columns = ['user_id', 'user_avg_session_value', 'user_std_session_value',
                                     'user_min_session_value', 'user_max_session_value', 'user_total_value']
        
        user_features = user_features.merge(user_session_stats, on='user_id', how='left')
    
    # User segmentation (EDA'dan öğrenilen)
    user_features['user_is_single_session'] = user_features['user_total_sessions'] == 1
    user_features['user_is_power_user'] = user_features['user_total_sessions'] > 10
    user_features['user_is_regular'] = (user_features['user_total_sessions'] >= 4) & (user_features['user_total_sessions'] <= 10)
    
    # Session features'a user features'ı ekle
    enhanced_session_features = session_features.merge(user_features, on='user_id', how='left')
    
    print(f"✅ User features session features'a eklendi")
    print(f"✅ Toplam feature sayısı: {len(enhanced_session_features.columns) - 1}")
    
    return enhanced_session_features

def create_categorical_features(session_features):
    """Kategorik features'ları encode eder"""
    print(f"\n🏷️ CATEGORICAL FEATURES ENCODING")
    print("=" * 50)
    
    # Label encoding için kategorik kolonlar
    categorical_cols = ['dominant_time_of_day', 'day_of_week']
    
    encoded_features = session_features.copy()
    
    for col in categorical_cols:
        if col in encoded_features.columns:
            le = LabelEncoder()
            encoded_features[f'{col}_encoded'] = le.fit_transform(encoded_features[col].astype(str))
            print(f"✅ {col} encode edildi -> {col}_encoded")
    
    # Boolean features'ı integer'a çevir
    boolean_cols = [col for col in encoded_features.columns if encoded_features[col].dtype == 'bool']
    for col in boolean_cols:
        encoded_features[col] = encoded_features[col].astype(int)
    
    print(f"✅ {len(boolean_cols)} boolean feature integer'a çevrildi")
    
    return encoded_features

def feature_importance_analysis(features_df, target_col='session_value'):
    """Feature importance analizi"""
    if target_col not in features_df.columns:
        print("⚠️ Target column bulunamadı, feature importance analizi yapılamıyor")
        return
    
    print(f"\n📊 FEATURE IMPORTANCE ANALİZİ")
    print("=" * 50)
    
    # Numerik features'ları seç
    numeric_cols = features_df.select_dtypes(include=[np.number]).columns.tolist()
    if target_col in numeric_cols:
        numeric_cols.remove(target_col)
    
    # Korelasyon analizi
    correlations = []
    for col in numeric_cols[:20]:  # İlk 20 feature
        try:
            corr = features_df[col].corr(features_df[target_col])
            if not np.isnan(corr):
                correlations.append((col, abs(corr), corr))
        except:
            continue
    
    # En yüksek korelasyonları göster
    correlations.sort(key=lambda x: x[1], reverse=True)
    
    print("🔝 EN YÜKSEK KORELASYONLU FEATURES (Top 15):")
    for i, (feature, abs_corr, corr) in enumerate(correlations[:15], 1):
        print(f"   {i:2d}. {feature:<30}: {corr:>7.4f} (|{abs_corr:.4f}|)")
    
    return correlations

def save_features(train_features, test_features):
    """Features'ları kaydet"""
    print(f"\n💾 FEATURES KAYDEDILIYOR")
    print("=" * 50)
    
    # Train features
    train_features.to_csv('train_features.csv', index=False)
    print(f"✅ Train features kaydedildi: train_features.csv")
    print(f"   Shape: {train_features.shape}")
    
    # Test features
    test_features.to_csv('test_features.csv', index=False)
    print(f"✅ Test features kaydedildi: test_features.csv")
    print(f"   Shape: {test_features.shape}")
    
    # Feature listesi
    feature_cols = [col for col in train_features.columns if col not in ['user_session', 'user_id', 'session_value']]
    
    with open('feature_list.txt', 'w') as f:
        f.write("DATATHON 2025 - FEATURE LIST\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Total Features: {len(feature_cols)}\n\n")
        
        for i, feature in enumerate(feature_cols, 1):
            f.write(f"{i:3d}. {feature}\n")
    
    print(f"✅ Feature listesi kaydedildi: feature_list.txt")
    print(f"   Toplam ML-ready features: {len(feature_cols)}")

def create_feature_summary(train_features, test_features, correlations):
    """Feature engineering özet raporu"""
    print(f"\n📋 FEATURE ENGINEERING ÖZETİ")
    print("=" * 70)
    
    feature_cols = [col for col in train_features.columns if col not in ['user_session', 'user_id', 'session_value']]
    
    # Feature kategorileri
    temporal_features = [col for col in feature_cols if any(term in col.lower() for term in ['hour', 'day', 'weekend', 'time', 'business', 'peak'])]
    event_features = [col for col in feature_cols if any(term in col.lower() for term in ['event', 'count_', 'ratio_', 'has_', 'completed_', 'is_single'])]
    user_features = [col for col in feature_cols if col.startswith('user_')]
    session_features = [col for col in feature_cols if col.startswith('session_') or col in ['total_events', 'unique_products', 'unique_categories']]
    sequence_features = [col for col in feature_cols if any(term in col.lower() for term in ['sequence', 'funnel', 'transition'])]
    
    print(f"📊 FEATURE KATEGORİLERİ:")
    print(f"   🕐 Temporal Features    : {len(temporal_features):2d}")
    print(f"   🔄 Event Features      : {len(event_features):2d}")
    print(f"   👤 User Features       : {len(user_features):2d}")
    print(f"   📊 Session Features    : {len(session_features):2d}")
    print(f"   🔗 Sequence Features   : {len(sequence_features):2d}")
    print(f"   📈 Toplam Features     : {len(feature_cols):2d}")
    
    print(f"\n🎯 VERİ SETİ BOYUTLARI:")
    print(f"   Train: {train_features.shape[0]:,} sessions x {train_features.shape[1]} columns")
    print(f"   Test : {test_features.shape[0]:,} sessions x {test_features.shape[1]} columns")
    
    if correlations:
        print(f"\n🔝 EN GÜÇLÜ FEATURE INSIGHTS:")
        for i, (feature, abs_corr, corr) in enumerate(correlations[:5], 1):
            direction = "pozitif" if corr > 0 else "negatif"
            print(f"   {i}. {feature}: {direction} korelasyon ({corr:.4f})")
    
    print(f"\n✅ Feature engineering tamamlandı!")
    print(f"🚀 Model geliştirmeye hazır!")

def main():
    """Ana fonksiyon"""
    print("🚀 Datathon 2025 - Temel Feature Engineering")
    print("=" * 70)
    
    # Veri yükle
    train_df, test_df = load_data()
    if train_df is None:
        return
    
    # Temporal features ekle
    train_df = extract_temporal_features(train_df)
    test_df = extract_temporal_features(test_df)
    
    # Session level features oluştur
    train_session_features = create_session_features(train_df, is_train=True)
    test_session_features = create_session_features(test_df, is_train=False)
    
    # User level features ekle
    train_enhanced_features = create_user_features(train_df, train_session_features)
    test_enhanced_features = create_user_features(test_df, test_session_features)
    
    # Categorical encoding
    train_final_features = create_categorical_features(train_enhanced_features)
    test_final_features = create_categorical_features(test_enhanced_features)
    
    # Feature importance analizi
    correlations = feature_importance_analysis(train_final_features)
    
    # Features'ları kaydet
    save_features(train_final_features, test_final_features)
    
    # Özet rapor
    create_feature_summary(train_final_features, test_final_features, correlations)

if __name__ == "__main__":
    main()
