#!/usr/bin/env python3
"""
Datathon 2025 - Week 2, Adım 6: Temporal Features Enhancement
============================================================

Bu script temporal features'ları geliştirir:
- Advanced seasonality features
- Trend decomposition
- Time-based interactions
- Temporal patterns in user behavior
- Session timing optimization
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def load_data():
    """Original ve feature data yükle"""
    print("📁 Veri setleri yükleniyor...")
    
    # Original data
    train_df = pd.read_csv('datasets/train.csv')
    test_df = pd.read_csv('datasets/test.csv')
    
    # Feature data (best performing so far - user segmentation)
    train_features = pd.read_csv('train_features.csv')
    test_features = pd.read_csv('test_features.csv')
    
    # Datetime conversion
    train_df['event_time'] = pd.to_datetime(train_df['event_time'])
    test_df['event_time'] = pd.to_datetime(test_df['event_time'])
    
    print(f"✅ Train: {train_df.shape} | Features: {train_features.shape}")
    print(f"✅ Test: {test_df.shape} | Features: {test_features.shape}")
    
    return train_df, test_df, train_features, test_features

def create_advanced_temporal_features(df):
    """Advanced temporal features oluştur"""
    print(f"\n⏰ ADVANCED TEMPORAL FEATURES")
    print("=" * 50)
    
    # Temel temporal extractions
    df['year'] = df['event_time'].dt.year
    df['month'] = df['event_time'].dt.month
    df['day'] = df['event_time'].dt.day
    df['hour'] = df['event_time'].dt.hour
    df['minute'] = df['event_time'].dt.minute
    df['day_of_week'] = df['event_time'].dt.dayofweek
    df['day_of_year'] = df['event_time'].dt.dayofyear
    df['week_of_year'] = df['event_time'].dt.isocalendar().week
    
    # Advanced time features
    df['is_weekend'] = df['day_of_week'].isin([5, 6])
    df['is_monday'] = df['day_of_week'] == 0
    df['is_friday'] = df['day_of_week'] == 4
    
    # Hour categorizations
    df['hour_category'] = pd.cut(
        df['hour'], 
        bins=[0, 6, 12, 18, 24], 
        labels=['Night', 'Morning', 'Afternoon', 'Evening'],
        include_lowest=True
    )
    
    # Business time features
    df['is_business_hours'] = (df['hour'] >= 9) & (df['hour'] <= 17)
    df['is_lunch_time'] = (df['hour'] >= 12) & (df['hour'] <= 14)
    df['is_evening_peak'] = (df['hour'] >= 18) & (df['hour'] <= 20)
    df['is_late_night'] = (df['hour'] >= 22) | (df['hour'] <= 6)
    
    # Shopping specific times
    df['is_shopping_prime'] = (
        (df['is_weekend'] & (df['hour'] >= 10) & (df['hour'] <= 20)) |
        (~df['is_weekend'] & (df['hour'] >= 18) & (df['hour'] <= 21))
    )
    
    # Month seasonality
    df['is_month_start'] = df['day'] <= 7
    df['is_month_mid'] = (df['day'] > 7) & (df['day'] <= 21)
    df['is_month_end'] = df['day'] > 21
    
    # Week position
    df['is_week_start'] = df['day_of_week'].isin([0, 1])  # Mon, Tue
    df['is_week_mid'] = df['day_of_week'].isin([2, 3])    # Wed, Thu
    df['is_week_end'] = df['day_of_week'].isin([4, 5, 6]) # Fri, Sat, Sun
    
    print(f"✅ {len([col for col in df.columns if col not in ['event_time', 'event_type', 'product_id', 'category_id', 'user_id', 'user_session', 'session_value']])} temporal features oluşturuldu")
    
    return df

def create_session_temporal_patterns(df):
    """Session-level temporal patterns"""
    print(f"\n📊 SESSION TEMPORAL PATTERNS")
    print("=" * 40)
    
    # Session-level temporal aggregations
    session_temporal = df.groupby('user_session').agg({
        'event_time': ['min', 'max', 'count'],
        'hour': ['min', 'max', 'mean', 'std'],
        'day_of_week': ['first', 'nunique'],
        'is_weekend': 'first',
        'is_business_hours': 'mean',
        'is_shopping_prime': 'mean',
        'is_evening_peak': 'mean',
        'hour_category': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else x.iloc[0]
    }).reset_index()
    
    # Flatten column names
    session_temporal.columns = [
        'user_session', 'session_start_time', 'session_end_time', 'session_event_count',
        'session_hour_min', 'session_hour_max', 'session_hour_mean', 'session_hour_std',
        'session_day_of_week', 'session_day_span', 'session_is_weekend',
        'session_business_hours_ratio', 'session_shopping_prime_ratio', 
        'session_evening_peak_ratio', 'session_dominant_hour_category'
    ]
    
    # Session duration in minutes
    session_temporal['session_duration_minutes'] = (
        session_temporal['session_end_time'] - session_temporal['session_start_time']
    ).dt.total_seconds() / 60
    
    # Session timing patterns
    session_temporal['session_start_hour'] = session_temporal['session_start_time'].dt.hour
    session_temporal['session_end_hour'] = session_temporal['session_end_time'].dt.hour
    
    # Session temporal behavior
    session_temporal['session_hour_span'] = (
        session_temporal['session_hour_max'] - session_temporal['session_hour_min']
    )
    
    # Session consistency (std of hours)
    session_temporal['session_temporal_consistency'] = (
        1 / (session_temporal['session_hour_std'] + 1)  # Higher is more consistent
    )
    
    # Session crosses time boundaries
    session_temporal['session_crosses_day'] = (
        session_temporal['session_start_time'].dt.date != session_temporal['session_end_time'].dt.date
    )
    
    session_temporal['session_crosses_business_hours'] = (
        session_temporal['session_hour_span'] > 8  # Spans more than business hours
    )
    
    print(f"📊 Session temporal features: {len(session_temporal.columns) - 1}")
    
    return session_temporal

def create_user_temporal_behavior(df):
    """User-level temporal behavior patterns"""
    print(f"\n👤 USER TEMPORAL BEHAVIOR")
    print("=" * 40)
    
    # User temporal preferences
    user_temporal = df.groupby('user_id').agg({
        'hour': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else x.mean(),
        'day_of_week': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else x.mean(),
        'is_weekend': 'mean',
        'is_business_hours': 'mean',
        'is_shopping_prime': 'mean',
        'is_evening_peak': 'mean',
        'event_time': ['min', 'max']
    }).reset_index()
    
    user_temporal.columns = [
        'user_id', 'user_preferred_hour', 'user_preferred_day', 'user_weekend_ratio',
        'user_business_hours_ratio', 'user_shopping_prime_ratio', 
        'user_evening_peak_ratio', 'user_first_event', 'user_last_event'
    ]
    
    # User activity span
    user_temporal['user_activity_span_days'] = (
        user_temporal['user_last_event'] - user_temporal['user_first_event']
    ).dt.days + 1
    
    # User temporal consistency
    user_hour_consistency = df.groupby('user_id')['hour'].std().reset_index()
    user_hour_consistency.columns = ['user_id', 'user_hour_consistency_std']
    user_temporal = user_temporal.merge(user_hour_consistency, on='user_id')
    
    user_temporal['user_temporal_consistency'] = (
        1 / (user_temporal['user_hour_consistency_std'] + 1)
    )
    
    # User temporal behavior classification
    user_temporal['user_is_night_owl'] = user_temporal['user_preferred_hour'] >= 20
    user_temporal['user_is_early_bird'] = user_temporal['user_preferred_hour'] <= 8
    user_temporal['user_is_weekend_shopper'] = user_temporal['user_weekend_ratio'] > 0.5
    user_temporal['user_is_business_hour_shopper'] = user_temporal['user_business_hours_ratio'] > 0.5
    
    print(f"📊 User temporal features: {len(user_temporal.columns) - 1}")
    
    return user_temporal

def create_temporal_trends(df):
    """Temporal trend analysis"""
    print(f"\n📈 TEMPORAL TRENDS ANALYSIS")
    print("=" * 40)
    
    # Daily aggregations for trend analysis
    daily_stats = df.groupby(df['event_time'].dt.date).agg({
        'event_type': 'count',
        'user_session': 'nunique',
        'user_id': 'nunique'
    }).reset_index()
    daily_stats.columns = ['date', 'daily_events', 'daily_sessions', 'daily_users']
    
    # Add trend features
    daily_stats['day_number'] = (pd.to_datetime(daily_stats['date']) - pd.to_datetime(daily_stats['date']).min()).dt.days
    
    # Linear trends
    from scipy import stats
    
    # Event trend
    slope_events, intercept, r_value, p_value, std_err = stats.linregress(
        daily_stats['day_number'], daily_stats['daily_events']
    )
    
    # Session trend  
    slope_sessions, _, _, _, _ = stats.linregress(
        daily_stats['day_number'], daily_stats['daily_sessions']
    )
    
    print(f"📊 Trend analysis:")
    print(f"   Events trend: {slope_events:.2f} events/day (r²={r_value**2:.3f})")
    print(f"   Sessions trend: {slope_sessions:.2f} sessions/day")
    
    # Add trend to session data
    session_trends = df.groupby('user_session').agg({
        'event_time': 'min'
    }).reset_index()
    session_trends['session_date'] = session_trends['event_time'].dt.date
    session_trends['session_day_number'] = (
        pd.to_datetime(session_trends['session_date']) - pd.to_datetime(daily_stats['date']).min()
    ).dt.days
    
    # Trend-based features
    session_trends['session_in_declining_period'] = session_trends['session_day_number'] > 10
    session_trends['session_trend_position'] = session_trends['session_day_number'] / session_trends['session_day_number'].max()
    
    print(f"📊 Trend features: {len(session_trends.columns) - 2}")
    
    return session_trends[['user_session', 'session_in_declining_period', 'session_trend_position']]

def create_cyclical_features(df):
    """Cyclical temporal features"""
    print(f"\n🔄 CYCLICAL FEATURES")
    print("=" * 40)
    
    # Session-level cyclical features
    session_cyclical = df.groupby('user_session').agg({
        'hour': 'mean',
        'day_of_week': 'first',
        'day_of_year': 'first'
    }).reset_index()
    
    # Convert to cyclical features using sin/cos
    # Hour (24-hour cycle)
    session_cyclical['hour_sin'] = np.sin(2 * np.pi * session_cyclical['hour'] / 24)
    session_cyclical['hour_cos'] = np.cos(2 * np.pi * session_cyclical['hour'] / 24)
    
    # Day of week (7-day cycle)
    session_cyclical['day_of_week_sin'] = np.sin(2 * np.pi * session_cyclical['day_of_week'] / 7)
    session_cyclical['day_of_week_cos'] = np.cos(2 * np.pi * session_cyclical['day_of_week'] / 7)
    
    # Day of year (365-day cycle) - for seasonality
    session_cyclical['day_of_year_sin'] = np.sin(2 * np.pi * session_cyclical['day_of_year'] / 365)
    session_cyclical['day_of_year_cos'] = np.cos(2 * np.pi * session_cyclical['day_of_year'] / 365)
    
    cyclical_features = session_cyclical[[
        'user_session', 'hour_sin', 'hour_cos', 'day_of_week_sin', 
        'day_of_week_cos', 'day_of_year_sin', 'day_of_year_cos'
    ]]
    
    print(f"📊 Cyclical features: {len(cyclical_features.columns) - 1}")
    
    return cyclical_features

def combine_temporal_features(train_df, test_df, train_features, test_features):
    """Tüm temporal features'ı combine et"""
    print(f"\n🔗 TEMPORAL FEATURES COMBINATION")
    print("=" * 50)
    
    print("🔄 Train temporal features...")
    # Train temporal features
    train_enhanced = create_advanced_temporal_features(train_df.copy())
    train_session_temporal = create_session_temporal_patterns(train_enhanced)
    train_user_temporal = create_user_temporal_behavior(train_enhanced)
    train_trends = create_temporal_trends(train_enhanced)
    train_cyclical = create_cyclical_features(train_enhanced)
    
    print("\n🔄 Test temporal features...")
    # Test temporal features
    test_enhanced = create_advanced_temporal_features(test_df.copy())
    test_session_temporal = create_session_temporal_patterns(test_enhanced)
    test_user_temporal = create_user_temporal_behavior(test_enhanced)
    test_trends = create_temporal_trends(test_enhanced)
    test_cyclical = create_cyclical_features(test_enhanced)
    
    # Combine with existing features
    print("\n🔗 Merging with existing features...")
    
    # Train combination
    train_combined = train_features.copy()
    train_combined = train_combined.merge(train_session_temporal, on='user_session', how='left')
    train_combined = train_combined.merge(train_user_temporal, on='user_id', how='left')
    train_combined = train_combined.merge(train_trends, on='user_session', how='left')
    train_combined = train_combined.merge(train_cyclical, on='user_session', how='left')
    
    # Test combination
    test_combined = test_features.copy()
    test_combined = test_combined.merge(test_session_temporal, on='user_session', how='left')
    test_combined = test_combined.merge(test_user_temporal, on='user_id', how='left')
    test_combined = test_combined.merge(test_trends, on='user_session', how='left')
    test_combined = test_combined.merge(test_cyclical, on='user_session', how='left')
    
    # Fill missing values with proper handling for different dtypes
    for col in train_combined.columns:
        if train_combined[col].dtype.name == 'category':
            # For categorical columns, use mode or a specific category
            if len(train_combined[col].cat.categories) > 0:
                mode_val = train_combined[col].mode().iloc[0] if len(train_combined[col].mode()) > 0 else train_combined[col].cat.categories[0]
                train_combined[col] = train_combined[col].fillna(mode_val)
            else:
                train_combined[col] = train_combined[col].astype(str).fillna('Unknown')
        elif train_combined[col].dtype in ['object', 'string']:
            train_combined[col] = train_combined[col].fillna('Unknown')
        else:
            train_combined[col] = train_combined[col].fillna(0)
    
    for col in test_combined.columns:
        if col in train_combined.columns:  # Only process common columns
            if test_combined[col].dtype.name == 'category':
                if len(test_combined[col].cat.categories) > 0:
                    mode_val = test_combined[col].mode().iloc[0] if len(test_combined[col].mode()) > 0 else test_combined[col].cat.categories[0]
                    test_combined[col] = test_combined[col].fillna(mode_val)
                else:
                    test_combined[col] = test_combined[col].astype(str).fillna('Unknown')
            elif test_combined[col].dtype in ['object', 'string']:
                test_combined[col] = test_combined[col].fillna('Unknown')
            else:
                test_combined[col] = test_combined[col].fillna(0)
    
    print(f"📊 Final feature counts:")
    print(f"   Train: {train_features.shape} → {train_combined.shape}")
    print(f"   Test: {test_features.shape} → {test_combined.shape}")
    
    return train_combined, test_combined

def evaluate_with_temporal_features(train_combined, test_combined):
    """Temporal features ile model evaluation"""
    print(f"\n🤖 MODEL EVALUATION WITH TEMPORAL FEATURES")
    print("=" * 60)
    
    # Common features seç
    exclude_cols = ['user_session', 'user_id', 'session_value', 'first_event_time', 'last_event_time',
                   'session_start_time', 'session_end_time', 'user_first_event', 'user_last_event']
    
    train_cols = set(train_combined.columns)
    test_cols = set(test_combined.columns)
    common_cols = train_cols.intersection(test_cols)
    
    feature_cols = [col for col in common_cols if col not in exclude_cols]
    feature_cols = [col for col in feature_cols if train_combined[col].dtype in ['int64', 'float64', 'bool']]
    
    # Convert boolean to int
    for col in feature_cols:
        if train_combined[col].dtype == 'bool':
            train_combined[col] = train_combined[col].astype(int)
            test_combined[col] = test_combined[col].astype(int)
    
    X = train_combined[feature_cols]
    y = train_combined['session_value']
    X_test = test_combined[feature_cols]
    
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
        'user_session': test_combined['user_session'],
        'session_value': y_test_pred
    })
    
    submission.to_csv('temporal_enhanced_submission.csv', index=False)
    
    print(f"\n📤 SUBMISSION OLUŞTURULDU")
    print(f"✅ temporal_enhanced_submission.csv")
    print(f"   Prediction stats:")
    print(f"      Min: {y_test_pred.min():.2f}")
    print(f"      Max: {y_test_pred.max():.2f}")
    print(f"      Mean: {y_test_pred.mean():.2f}")
    print(f"      Std: {y_test_pred.std():.2f}")
    
    return results

def main():
    """Ana fonksiyon"""
    print("🚀 Week 2 - Adım 6: Temporal Features Enhancement")
    print("=" * 70)
    
    # Veri yükle
    train_df, test_df, train_features, test_features = load_data()
    
    # Temporal features combine et
    train_combined, test_combined = combine_temporal_features(
        train_df, test_df, train_features, test_features
    )
    
    # Model evaluation
    results = evaluate_with_temporal_features(train_combined, test_combined)
    
    # Sonuçları kaydet
    results_df = pd.DataFrame(results)
    results_df.to_csv('temporal_enhanced_results.csv', index=False)
    
    print(f"\n✅ Temporal features enhancement tamamlandı!")
    print(f"📁 Dosyalar:")
    print(f"   - temporal_enhanced_submission.csv")
    print(f"   - temporal_enhanced_results.csv")

if __name__ == "__main__":
    main()
