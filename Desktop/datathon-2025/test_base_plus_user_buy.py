#!/usr/bin/env python3
"""
Base Dataset + User Buy Feature Test
===================================

Base train.csv ve test.csv değişkenlerine sadece user_buy feature'ını ekleyerek
MSE performansını test ediyoruz.

Base features:
- user_session, user_id, event_type, product_id, category_id, event_time
- session_value (sadece train için)

+ 1 Engineered feature:
- user_buy (user'ın toplam satın alma sayısı)
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings
warnings.filterwarnings('ignore')

def load_base_datasets():
    """Orijinal base datasets'ları yükle"""
    print("📁 Base datasets yükleniyor...")
    
    try:
        train_df = pd.read_csv('datasets/train.csv')
        test_df = pd.read_csv('datasets/test.csv')
        
        print(f"✅ Train: {train_df.shape}")
        print(f"✅ Test: {test_df.shape}")
        
        return train_df, test_df
        
    except FileNotFoundError:
        print("❌ Base CSV files bulunamadı!")
        return None, None

def create_user_buy_feature(train_df, test_df):
    """user_buy feature'ını oluştur (user'ın toplam satın alma sayısı)"""
    print("🛒 user_buy feature oluşturuluyor...")
    
    # Tüm datayı birleştir (train + test)
    all_df = pd.concat([train_df, test_df], ignore_index=True)
    
    # Her user için toplam BUY event sayısını hesapla
    user_buy_counts = all_df[all_df['event_type'] == 'BUY'].groupby('user_id').size().to_dict()
    
    # user_buy feature'ını ekle
    train_df['user_buy'] = train_df['user_id'].map(user_buy_counts).fillna(0).astype(int)
    test_df['user_buy'] = test_df['user_id'].map(user_buy_counts).fillna(0).astype(int)
    
    print(f"✅ user_buy feature eklendi")
    print(f"   Train user_buy stats: min={train_df['user_buy'].min()}, max={train_df['user_buy'].max()}, mean={train_df['user_buy'].mean():.2f}")
    print(f"   Test user_buy stats: min={test_df['user_buy'].min()}, max={test_df['user_buy'].max()}, mean={test_df['user_buy'].mean():.2f}")
    
    return train_df, test_df

def prepare_base_plus_user_buy_features(train_df, test_df):
    """Base features + user_buy için session-level aggregation"""
    print("🔧 Base + user_buy features hazırlanıyor...")
    
    def aggregate_session_features(df, is_train=True):
        """Session-level aggregation for base + user_buy"""
        
        # Session-level basic aggregations
        session_agg = df.groupby('user_session').agg({
            'user_id': 'first',
            'event_type': ['count', lambda x: list(x)],  # total events, event sequence
            'product_id': 'nunique',  # unique products
            'category_id': 'nunique',  # unique categories
            'user_buy': 'first'  # user_buy (same for all events in session)
        }).reset_index()
        
        # Flatten column names
        session_agg.columns = ['user_session', 'user_id', 'total_events', 'event_sequence', 
                              'unique_products', 'unique_categories', 'user_buy']
        
        # Event type counts
        event_types = ['VIEW', 'ADD_CART', 'REMOVE_CART', 'BUY']
        for event_type in event_types:
            session_agg[f'count_{event_type.lower()}'] = session_agg['event_sequence'].apply(
                lambda x: x.count(event_type)
            )
        
        # Event type indicators (has_*)
        for event_type in event_types:
            session_agg[f'has_{event_type.lower()}'] = (session_agg[f'count_{event_type.lower()}'] > 0).astype(int)
        
        # Drop event_sequence (not needed anymore)
        session_agg = session_agg.drop('event_sequence', axis=1)
        
        # Add session_value if train
        if is_train and 'session_value' in df.columns:
            session_values = df.groupby('user_session')['session_value'].first().reset_index()
            session_agg = session_agg.merge(session_values, on='user_session', how='left')
        
        return session_agg
    
    # Create session-level features
    train_features = aggregate_session_features(train_df, is_train=True)
    test_features = aggregate_session_features(test_df, is_train=False)
    
    print(f"✅ Train session features: {train_features.shape}")
    print(f"✅ Test session features: {test_features.shape}")
    
    # Feature columns (exclude meta columns)
    exclude_cols = ['user_session', 'user_id']
    if 'session_value' in train_features.columns:
        exclude_cols.append('session_value')
    
    feature_cols = [col for col in train_features.columns if col not in exclude_cols]
    
    print(f"📊 Total features: {len(feature_cols)}")
    print(f"📊 Features: {feature_cols}")
    
    return train_features, test_features, feature_cols

def evaluate_base_plus_user_buy_models(train_features, feature_cols):
    """Base + user_buy features ile model performansını değerlendir"""
    print("🤖 Base + user_buy models değerlendiriliyor...")
    
    X = train_features[feature_cols]
    y = train_features['session_value']
    
    # Models
    models = {
        'LinearRegression': LinearRegression(),
        'Ridge': Ridge(random_state=42),
        'RandomForest': RandomForestRegressor(random_state=42, n_estimators=100),
        'ExtraTrees': ExtraTreesRegressor(random_state=42, n_estimators=100)
    }
    
    results = []
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    for name, model in models.items():
        print(f"   🔄 {name} training...")
        
        # Cross-validation
        cv_scores = []
        oof_preds = np.zeros(len(X))
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
            X_fold_train, X_fold_val = X.iloc[train_idx], X.iloc[val_idx]
            y_fold_train, y_fold_val = y.iloc[train_idx], y.iloc[val_idx]
            
            # Scale features for linear models
            if name in ['LinearRegression', 'Ridge']:
                scaler = StandardScaler()
                X_fold_train_scaled = scaler.fit_transform(X_fold_train)
                X_fold_val_scaled = scaler.transform(X_fold_val)
                
                model.fit(X_fold_train_scaled, y_fold_train)
                fold_preds = model.predict(X_fold_val_scaled)
            else:
                model.fit(X_fold_train, y_fold_train)
                fold_preds = model.predict(X_fold_val)
            
            oof_preds[val_idx] = fold_preds
            fold_mse = mean_squared_error(y_fold_val, fold_preds)
            cv_scores.append(fold_mse)
        
        # Overall metrics
        mse = mean_squared_error(y, oof_preds)
        r2 = r2_score(y, oof_preds)
        
        results.append({
            'Model': name,
            'MSE': mse,
            'RMSE': np.sqrt(mse),
            'R2': r2,
            'CV_Mean_MSE': np.mean(cv_scores),
            'CV_Std_MSE': np.std(cv_scores)
        })
        
        print(f"      MSE: {mse:.2f}, R²: {r2:.4f}")
    
    return results

def create_submission_base_plus_user_buy(train_features, test_features, feature_cols):
    """Base + user_buy ile en iyi model submission oluştur"""
    print("📄 Base + user_buy submission oluşturuluyor...")
    
    X_train = train_features[feature_cols]
    y_train = train_features['session_value']
    X_test = test_features[feature_cols]
    
    # En basit ve etkili model: Ridge
    model = Ridge(random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train final model
    model.fit(X_train_scaled, y_train)
    
    # Predict test
    test_preds = model.predict(X_test_scaled)
    
    # Create submission
    submission = pd.DataFrame({
        'user_session': test_features['user_session'],
        'session_value': test_preds
    })
    
    filename = "BASE_PLUS_USER_BUY_SUBMISSION_ridge.csv"
    submission.to_csv(filename, index=False)
    
    print(f"✅ Submission saved: {filename}")
    
    return submission, filename

def save_results_comparison(results, feature_cols):
    """Sonuçları CSV'ye kaydet"""
    print("💾 Base + user_buy results kaydediliyor...")
    
    # Results DataFrame
    df_results = pd.DataFrame(results)
    
    # Add comparison info
    comparison_info = {
        'Method': 'Base + user_buy Feature',
        'Total_Features': len(feature_cols),
        'Feature_List': ', '.join(feature_cols),
        'Best_Model': df_results.loc[df_results['MSE'].idxmin(), 'Model'],
        'Best_MSE': df_results['MSE'].min(),
        'Best_R2': df_results.loc[df_results['MSE'].idxmin(), 'R2'],
        'Baseline_MSE': 257.96,  # User Segmentation baseline
        'MSE_Change_vs_Baseline': (df_results['MSE'].min() - 257.96) / 257.96 * 100
    }
    
    # Save detailed results
    filename_results = "base_plus_user_buy_results.csv"
    df_results.to_csv(filename_results, index=False)
    
    # Save comparison
    filename_comparison = "base_plus_user_buy_comparison.csv"
    pd.DataFrame([comparison_info]).to_csv(filename_comparison, index=False)
    
    print(f"✅ Results saved: {filename_results}")
    print(f"✅ Comparison saved: {filename_comparison}")
    
    return df_results, comparison_info

def display_results_summary(results, comparison_info, feature_cols):
    """Sonuçları konsola yazdır"""
    print(f"\n🏆 BASE + USER_BUY FEATURE RESULTS SUMMARY")
    print("=" * 80)
    
    print(f"📊 Method: Base Dataset + user_buy Feature")
    print(f"📊 Total Features: {len(feature_cols)}")
    print(f"📊 Features: {', '.join(feature_cols)}")
    
    print(f"\n🤖 MODEL PERFORMANCE COMPARISON:")
    df_results = pd.DataFrame(results)
    
    for _, row in df_results.iterrows():
        print(f"   {row['Model']:<15s}: MSE={row['MSE']:7.2f}, R²={row['R2']:6.4f}")
    
    best_mse = df_results['MSE'].min()
    best_model = df_results.loc[df_results['MSE'].idxmin(), 'Model']
    
    print(f"\n🥇 BEST RESULT:")
    print(f"   Model: {best_model}")
    print(f"   MSE: {best_mse:.2f}")
    print(f"   R²: {df_results.loc[df_results['MSE'].idxmin(), 'R2']:.4f}")
    
    print(f"\n📈 COMPARISON vs USER SEGMENTATION BASELINE:")
    print(f"   Baseline MSE (User Segmentation): 257.96")
    print(f"   Current MSE (Base + user_buy): {best_mse:.2f}")
    print(f"   MSE Change: {comparison_info['MSE_Change_vs_Baseline']:+.1f}%")
    
    if best_mse > 257.96:
        print(f"   🔴 Base + user_buy is WORSE than baseline")
    else:
        print(f"   🟢 Base + user_buy is BETTER than baseline")

def main():
    """Ana fonksiyon"""
    print("🚀 Base Dataset + user_buy Feature Analysis")
    print("=" * 80)
    
    # Base datasets'ları yükle
    train_df, test_df = load_base_datasets()
    if train_df is None:
        return
    
    # user_buy feature'ını oluştur
    train_df, test_df = create_user_buy_feature(train_df, test_df)
    
    # Base + user_buy features hazırla
    train_features, test_features, feature_cols = prepare_base_plus_user_buy_features(train_df, test_df)
    
    # Model performansını değerlendir
    results = evaluate_base_plus_user_buy_models(train_features, feature_cols)
    
    # Submission oluştur
    submission, submission_file = create_submission_base_plus_user_buy(train_features, test_features, feature_cols)
    
    # Sonuçları kaydet
    df_results, comparison_info = save_results_comparison(results, feature_cols)
    
    # Özet göster
    display_results_summary(results, comparison_info, feature_cols)
    
    print(f"\n✅ Analysis tamamlandı!")
    print(f"📁 Submission file: {submission_file}")
    print(f"📊 Features tested: {len(feature_cols)}")
    print(f"🎯 Method: Base + user_buy only")

if __name__ == "__main__":
    main()
