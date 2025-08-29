#!/usr/bin/env python3
"""
Datathon 2025 - Week 2, Adım 5: User Segmentation Features
==========================================================

Bu script user segmentation features oluşturur:
- K-means clustering based features
- User behavior pattern features
- User lifecycle features
- RFM-style segmentation features
- User value tier features
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

def load_data():
    """Original ve feature data yükle"""
    print("📁 Veri setleri yükleniyor...")
    
    # Original data
    train_df = pd.read_csv('datasets/train.csv')
    test_df = pd.read_csv('datasets/test.csv')
    
    # Feature data
    train_features = pd.read_csv('train_features.csv')
    test_features = pd.read_csv('test_features.csv')
    
    # Datetime conversion
    train_df['event_time'] = pd.to_datetime(train_df['event_time'])
    test_df['event_time'] = pd.to_datetime(test_df['event_time'])
    
    print(f"✅ Train: {train_df.shape} | Features: {train_features.shape}")
    print(f"✅ Test: {test_df.shape} | Features: {test_features.shape}")
    
    return train_df, test_df, train_features, test_features

def create_user_aggregations(df):
    """User level aggregations oluştur"""
    print(f"\n👤 USER AGGREGATIONS")
    print("=" * 40)
    
    user_stats = df.groupby('user_id').agg({
        'user_session': 'nunique',
        'event_type': ['count', lambda x: x.value_counts().to_dict()],
        'product_id': 'nunique',
        'category_id': 'nunique',
        'event_time': ['min', 'max']
    }).reset_index()
    
    # Flatten column names
    user_stats.columns = ['user_id', 'total_sessions', 'total_events', 'event_distribution',
                         'unique_products', 'unique_categories', 'first_event', 'last_event']
    
    # Additional calculations
    user_stats['activity_span_days'] = (user_stats['last_event'] - user_stats['first_event']).dt.days + 1
    user_stats['events_per_session'] = user_stats['total_events'] / user_stats['total_sessions']
    user_stats['products_per_session'] = user_stats['unique_products'] / user_stats['total_sessions']
    
    # Event type distributions
    event_types = ['VIEW', 'ADD_CART', 'REMOVE_CART', 'BUY']
    for event_type in event_types:
        user_stats[f'count_{event_type.lower()}'] = user_stats['event_distribution'].apply(
            lambda x: x.get(event_type, 0) if isinstance(x, dict) else 0
        )
        user_stats[f'ratio_{event_type.lower()}'] = user_stats[f'count_{event_type.lower()}'] / user_stats['total_events']
    
    # User behavior classification
    user_stats['is_buyer'] = user_stats['count_buy'] > 0
    user_stats['is_browser_only'] = (user_stats['count_view'] > 0) & (user_stats['count_buy'] == 0)
    user_stats['is_cart_user'] = user_stats['count_add_cart'] > 0
    
    # Dominant behavior
    def get_dominant_behavior(row):
        behaviors = {
            'buyer': row['count_buy'],
            'cart_user': row['count_add_cart'],
            'browser': row['count_view'],
            'remover': row['count_remove_cart']
        }
        return max(behaviors, key=behaviors.get)
    
    user_stats['dominant_behavior'] = user_stats.apply(get_dominant_behavior, axis=1)
    
    print(f"📊 User aggregations oluşturuldu: {len(user_stats):,} users")
    print(f"📊 Buyer ratio: {user_stats['is_buyer'].mean():.3f}")
    print(f"📊 Browser-only ratio: {user_stats['is_browser_only'].mean():.3f}")
    
    return user_stats

def create_user_clusters(user_stats, n_clusters=5):
    """K-means clustering ile user segmentleri oluştur"""
    print(f"\n🔬 USER CLUSTERING (K={n_clusters})")
    print("=" * 40)
    
    # Clustering için features seç
    clustering_features = [
        'total_sessions', 'total_events', 'unique_products', 'unique_categories',
        'activity_span_days', 'events_per_session', 'products_per_session',
        'count_view', 'count_add_cart', 'count_remove_cart', 'count_buy'
    ]
    
    # Prepare data
    X_cluster = user_stats[clustering_features].fillna(0)
    
    # Standardize
    scaler = StandardScaler()
    X_cluster_scaled = scaler.fit_transform(X_cluster)
    
    # K-means clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    user_stats['cluster'] = kmeans.fit_predict(X_cluster_scaled)
    
    # Cluster analysis
    cluster_analysis = user_stats.groupby('cluster')[clustering_features].mean()
    
    print(f"📊 Cluster centroids:")
    for cluster_id in range(n_clusters):
        cluster_data = cluster_analysis.loc[cluster_id]
        cluster_size = (user_stats['cluster'] == cluster_id).sum()
        cluster_pct = cluster_size / len(user_stats) * 100
        
        print(f"\n   🏷️ Cluster {cluster_id} ({cluster_size:,} users, {cluster_pct:.1f}%):")
        print(f"      Sessions: {cluster_data['total_sessions']:.1f}")
        print(f"      Events: {cluster_data['total_events']:.1f}")
        print(f"      Products: {cluster_data['unique_products']:.1f}")
        print(f"      BUY events: {cluster_data['count_buy']:.1f}")
        
        # Cluster characterization
        if cluster_data['count_buy'] > 2:
            cluster_type = "Heavy Buyers"
        elif cluster_data['total_sessions'] > 5:
            cluster_type = "Frequent Users"
        elif cluster_data['count_add_cart'] > cluster_data['count_view']:
            cluster_type = "Cart-focused"
        elif cluster_data['count_view'] > 5:
            cluster_type = "Browsers"
        else:
            cluster_type = "Light Users"
        
        print(f"      Type: {cluster_type}")
    
    # Add cluster distances (distance to each centroid)
    cluster_distances = np.sqrt(((X_cluster_scaled[:, np.newaxis, :] - kmeans.cluster_centers_[np.newaxis, :, :]) ** 2).sum(axis=2))
    
    for i in range(n_clusters):
        user_stats[f'distance_to_cluster_{i}'] = cluster_distances[:, i]
    
    print(f"\n✅ Clustering tamamlandı: {n_clusters} clusters + {n_clusters} distance features")
    
    return user_stats, kmeans, scaler

def create_rfm_features(train_df, user_stats):
    """RFM-style segmentation features"""
    print(f"\n💎 RFM-STYLE FEATURES")
    print("=" * 40)
    
    # Calculate session-level metrics for each user
    session_metrics = train_df.groupby(['user_id', 'user_session']).agg({
        'event_time': 'max',  # Last event time of session
        'event_type': 'count'  # Events in session
    }).reset_index()
    session_metrics.columns = ['user_id', 'user_session', 'session_end_time', 'session_events']
    
    # Get session values
    session_values = train_df.groupby('user_session')['session_value'].first().reset_index()
    session_metrics = session_metrics.merge(session_values, on='user_session', how='left')
    
    # RFM calculations per user
    reference_date = train_df['event_time'].max()
    
    rfm_features = session_metrics.groupby('user_id').agg({
        'session_end_time': lambda x: (reference_date - x.max()).days,  # Recency
        'user_session': 'count',  # Frequency
        'session_value': 'sum'  # Monetary
    }).reset_index()
    
    rfm_features.columns = ['user_id', 'rfm_recency', 'rfm_frequency', 'rfm_monetary']
    
    # Add to user_stats
    user_stats = user_stats.merge(rfm_features, on='user_id', how='left')
    
    # RFM scoring (1-5 scale)
    for col in ['rfm_recency', 'rfm_frequency', 'rfm_monetary']:
        try:
            if col == 'rfm_recency':
                # Lower recency is better (more recent)
                user_stats[f'{col}_score'] = pd.qcut(user_stats[col], 5, labels=[5,4,3,2,1], duplicates='drop')
            else:
                # Higher frequency/monetary is better
                user_stats[f'{col}_score'] = pd.qcut(user_stats[col], 5, labels=[1,2,3,4,5], duplicates='drop')
        except ValueError:
            # If qcut fails due to duplicates, use rank-based scoring
            user_stats[f'{col}_score'] = pd.cut(user_stats[col].rank(method='first'), 5, labels=[1,2,3,4,5] if col != 'rfm_recency' else [5,4,3,2,1])
    
    # Combined RFM score
    user_stats['rfm_score'] = (
        user_stats['rfm_recency_score'].astype(float) +
        user_stats['rfm_frequency_score'].astype(float) +
        user_stats['rfm_monetary_score'].astype(float)
    )
    
    # RFM segments
    def get_rfm_segment(row):
        if row['rfm_score'] >= 12:
            return 'Champions'
        elif row['rfm_score'] >= 10:
            return 'Loyal'
        elif row['rfm_score'] >= 8:
            return 'Potential'
        elif row['rfm_score'] >= 6:
            return 'At Risk'
        else:
            return 'Lost'
    
    user_stats['rfm_segment'] = user_stats.apply(get_rfm_segment, axis=1)
    
    print(f"📊 RFM segmentation:")
    segment_counts = user_stats['rfm_segment'].value_counts()
    for segment, count in segment_counts.items():
        print(f"   {segment}: {count:,} users ({count/len(user_stats)*100:.1f}%)")
    
    return user_stats

def create_user_lifecycle_features(user_stats):
    """User lifecycle features"""
    print(f"\n📈 USER LIFECYCLE FEATURES")
    print("=" * 40)
    
    # Session frequency classification
    user_stats['session_frequency_tier'] = pd.cut(
        user_stats['total_sessions'], 
        bins=[0, 1, 3, 10, float('inf')], 
        labels=['One-time', 'Occasional', 'Regular', 'Power']
    )
    
    # Event intensity classification
    user_stats['event_intensity_tier'] = pd.cut(
        user_stats['events_per_session'],
        bins=[0, 1, 3, 10, float('inf')],
        labels=['Light', 'Moderate', 'Active', 'Intense']
    )
    
    # Product exploration classification
    user_stats['exploration_tier'] = pd.cut(
        user_stats['unique_products'],
        bins=[0, 1, 5, 20, float('inf')],
        labels=['Focused', 'Selective', 'Exploratory', 'Diverse']
    )
    
    # Purchase behavior classification
    conditions = [
        user_stats['count_buy'] == 0,
        user_stats['count_buy'] <= 2,
        user_stats['count_buy'] <= 10,
        user_stats['count_buy'] > 10
    ]
    choices = ['Non-buyer', 'Light-buyer', 'Regular-buyer', 'Heavy-buyer']
    user_stats['purchase_tier'] = np.select(conditions, choices, default='Non-buyer')
    
    # User maturity (based on activity span)
    user_stats['user_maturity'] = pd.cut(
        user_stats['activity_span_days'],
        bins=[0, 1, 7, 14, float('inf')],
        labels=['New', 'Recent', 'Established', 'Veteran']
    )
    
    print(f"📊 Lifecycle tiers oluşturuldu:")
    for tier_col in ['session_frequency_tier', 'event_intensity_tier', 'exploration_tier', 'purchase_tier', 'user_maturity']:
        print(f"   {tier_col}: {user_stats[tier_col].nunique()} categories")
    
    return user_stats

def create_session_level_user_features(train_features, test_features, user_stats):
    """Session level'da user features ekle"""
    print(f"\n🔗 SESSION-LEVEL USER FEATURES")
    print("=" * 50)
    
    # Numerical user features
    user_numeric_features = [
        'total_sessions', 'total_events', 'unique_products', 'unique_categories',
        'activity_span_days', 'events_per_session', 'products_per_session',
        'count_view', 'count_add_cart', 'count_remove_cart', 'count_buy',
        'ratio_view', 'ratio_add_cart', 'ratio_remove_cart', 'ratio_buy',
        'cluster', 'rfm_recency', 'rfm_frequency', 'rfm_monetary', 'rfm_score'
    ]
    
    # Distance features
    distance_features = [col for col in user_stats.columns if col.startswith('distance_to_cluster_')]
    user_numeric_features.extend(distance_features)
    
    # Boolean features
    user_boolean_features = ['is_buyer', 'is_browser_only', 'is_cart_user']
    
    # Select available features
    available_features = [col for col in user_numeric_features + user_boolean_features if col in user_stats.columns]
    
    user_features_subset = user_stats[['user_id'] + available_features]
    
    # Merge with train features
    train_enhanced = train_features.merge(user_features_subset, on='user_id', how='left')
    
    # For test, get user stats from train users, or use default values for new users
    test_enhanced = test_features.merge(user_features_subset, on='user_id', how='left')
    
    # Fill missing values with defaults for new users in test
    for col in available_features:
        if col in train_enhanced.columns and col in test_enhanced.columns:
            if col.startswith('ratio_') or col.startswith('is_'):
                train_enhanced[col] = train_enhanced[col].fillna(0)
                test_enhanced[col] = test_enhanced[col].fillna(0)
            else:
                # Use median for numeric features
                median_val = train_enhanced[col].median()
                train_enhanced[col] = train_enhanced[col].fillna(median_val)
                test_enhanced[col] = test_enhanced[col].fillna(median_val)
    
    print(f"📊 Session features enhanced:")
    print(f"   Train: {train_features.shape} → {train_enhanced.shape}")
    print(f"   Test: {test_features.shape} → {test_enhanced.shape}")
    print(f"   Added user features: {len(available_features)}")
    
    return train_enhanced, test_enhanced

def evaluate_with_user_features(train_enhanced, test_enhanced):
    """User features ile model evaluation"""
    print(f"\n🤖 MODEL EVALUATION WITH USER FEATURES")
    print("=" * 60)
    
    # Common features seç
    exclude_cols = ['user_session', 'user_id', 'session_value', 'first_event_time', 'last_event_time']
    
    train_cols = set(train_enhanced.columns)
    test_cols = set(test_enhanced.columns)
    common_cols = train_cols.intersection(test_cols)
    
    feature_cols = [col for col in common_cols if col not in exclude_cols]
    feature_cols = [col for col in feature_cols if train_enhanced[col].dtype in ['int64', 'float64']]
    
    X = train_enhanced[feature_cols]
    y = train_enhanced['session_value']
    X_test = test_enhanced[feature_cols]
    
    print(f"📊 Features used: {len(feature_cols)}")
    
    # Train/validation split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Models
    models = {
        'RandomForest': RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1),
        'Ridge': Ridge(alpha=10.0, random_state=42)
    }
    
    results = []
    
    for model_name, model in models.items():
        print(f"\n🔄 {model_name}:")
        
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        
        mse = mean_squared_error(y_val, y_pred)
        r2 = r2_score(y_val, y_pred)
        
        print(f"   MSE: {mse:.2f}")
        print(f"   R²: {r2:.4f}")
        
        results.append({
            'model': model_name,
            'mse': mse,
            'r2': r2,
            'trained_model': model
        })
    
    # Best model seç
    best_result = min(results, key=lambda x: x['mse'])
    
    print(f"\n🏆 EN İYİ MODEL: {best_result['model']}")
    print(f"   MSE: {best_result['mse']:.2f}")
    print(f"   R²: {best_result['r2']:.4f}")
    
    # Test predictions
    best_model = best_result['trained_model']
    best_model.fit(X, y)  # Full train data
    y_test_pred = best_model.predict(X_test)
    y_test_pred = np.clip(y_test_pred, 0, None)
    
    # Submission
    submission = pd.DataFrame({
        'user_session': test_enhanced['user_session'],
        'session_value': y_test_pred
    })
    
    submission.to_csv('user_segmentation_submission.csv', index=False)
    
    print(f"\n📤 SUBMISSION OLUŞTURULDU")
    print(f"✅ user_segmentation_submission.csv")
    print(f"   Prediction stats:")
    print(f"      Min: {y_test_pred.min():.2f}")
    print(f"      Max: {y_test_pred.max():.2f}")
    print(f"      Mean: {y_test_pred.mean():.2f}")
    print(f"      Std: {y_test_pred.std():.2f}")
    
    return results

def main():
    """Ana fonksiyon"""
    print("🚀 Week 2 - Adım 5: User Segmentation Features")
    print("=" * 70)
    
    # Veri yükle
    train_df, test_df, train_features, test_features = load_data()
    
    # User aggregations oluştur (sadece train data ile)
    user_stats = create_user_aggregations(train_df)
    
    # User clustering
    user_stats, kmeans, scaler = create_user_clusters(user_stats, n_clusters=5)
    
    # RFM features
    user_stats = create_rfm_features(train_df, user_stats)
    
    # Lifecycle features
    user_stats = create_user_lifecycle_features(user_stats)
    
    # Session-level features oluştur
    train_enhanced, test_enhanced = create_session_level_user_features(
        train_features, test_features, user_stats
    )
    
    # Model evaluation
    results = evaluate_with_user_features(train_enhanced, test_enhanced)
    
    # Sonuçları kaydet
    results_df = pd.DataFrame(results)
    results_df.to_csv('user_segmentation_results.csv', index=False)
    
    user_stats.to_csv('user_segmentation_analysis.csv', index=False)
    
    print(f"\n✅ User segmentation features tamamlandı!")
    print(f"📁 Dosyalar:")
    print(f"   - user_segmentation_submission.csv")
    print(f"   - user_segmentation_results.csv")
    print(f"   - user_segmentation_analysis.csv")

if __name__ == "__main__":
    main()
