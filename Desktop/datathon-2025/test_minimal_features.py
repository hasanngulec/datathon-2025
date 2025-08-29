#!/usr/bin/env python3
"""
Minimal Features Test - Sadece has_buy ve count_buy
==================================================

Bu script sadece en önemli 2 feature (has_buy, count_buy) ile 
model performance'ını test eder ve MSE değişimini kontrol eder.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, cross_val_score
import warnings
warnings.filterwarnings('ignore')

def load_best_features():
    """En iyi features'ı yükle"""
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

def prepare_data_comparison(train_features, test_features):
    """Full features vs minimal features hazırla"""
    print("\n🔧 VERİ HAZIRLAMA - FULL vs MINIMAL COMPARISON")
    print("=" * 70)
    
    # Common features seç (Full dataset)
    exclude_cols = ['user_session', 'user_id', 'session_value', 'first_event_time', 'last_event_time']
    
    train_cols = set(train_features.columns)
    test_cols = set(test_features.columns)
    common_cols = train_cols.intersection(test_cols)
    
    feature_cols = [col for col in common_cols if col not in exclude_cols]
    feature_cols = [col for col in feature_cols if train_features[col].dtype in ['int64', 'float64']]
    
    # Full feature set
    X_full = train_features[feature_cols]
    y = train_features['session_value']
    X_test_full = test_features[feature_cols]
    
    # Check if has_buy and count_buy exist
    minimal_features = ['has_buy', 'count_buy']
    available_minimal = [f for f in minimal_features if f in X_full.columns]
    
    if len(available_minimal) != 2:
        print(f"❌ Required features not found!")
        print(f"   Looking for: {minimal_features}")
        print(f"   Available: {available_minimal}")
        print(f"   Available columns: {list(X_full.columns)}")
        return None, None, None, None, None, None
    
    # Minimal feature set - sadece has_buy ve count_buy
    X_minimal = train_features[minimal_features]
    X_test_minimal = test_features[minimal_features]
    
    # Missing values check
    for X_data in [X_full, X_minimal, X_test_full, X_test_minimal]:
        if X_data.isnull().sum().sum() > 0:
            from sklearn.impute import SimpleImputer
            imputer = SimpleImputer(strategy='median')
            X_data = pd.DataFrame(imputer.fit_transform(X_data), columns=X_data.columns, index=X_data.index)
    
    print(f"✅ Full features: {len(feature_cols)}")
    print(f"✅ Minimal features: {len(minimal_features)}")
    print(f"✅ Train samples: {len(X_full):,}")
    print(f"✅ Test samples: {len(X_test_full):,}")
    
    print(f"\n📊 Minimal features:")
    for feature in minimal_features:
        print(f"   🔹 {feature}")
    
    return X_full, X_minimal, y, X_test_full, X_test_minimal, feature_cols

def compare_model_performance(X_full, X_minimal, y):
    """Full vs Minimal features ile model performance karşılaştır"""
    print(f"\n🏆 MODEL PERFORMANCE COMPARISON")
    print("=" * 60)
    
    # Models to test
    models = {
        'RandomForest': RandomForestRegressor(random_state=42, n_jobs=-1),
        'ExtraTrees': ExtraTreesRegressor(random_state=42, n_jobs=-1),
        'Ridge': Ridge(alpha=1.0, random_state=42)
    }
    
    # Train/validation split
    X_full_train, X_full_val, y_train, y_val = train_test_split(X_full, y, test_size=0.2, random_state=42)
    X_minimal_train, X_minimal_val, _, _ = train_test_split(X_minimal, y, test_size=0.2, random_state=42)
    
    results = []
    
    for model_name, model in models.items():
        print(f"\n🔄 {model_name}:")
        print("-" * 40)
        
        # Full features
        print("  📊 FULL FEATURES:")
        model_full = type(model)(**model.get_params())
        
        # Cross-validation
        cv_scores_full = cross_val_score(model_full, X_full_train, y_train, cv=3, 
                                       scoring='neg_mean_squared_error', n_jobs=-1)
        cv_mse_full = -cv_scores_full.mean()
        
        # Validation
        model_full.fit(X_full_train, y_train)
        y_val_pred_full = model_full.predict(X_full_val)
        val_mse_full = mean_squared_error(y_val, y_val_pred_full)
        val_r2_full = r2_score(y_val, y_val_pred_full)
        
        print(f"     CV MSE: {cv_mse_full:.2f}")
        print(f"     Val MSE: {val_mse_full:.2f} | R²: {val_r2_full:.4f}")
        
        # Minimal features
        print("  🎯 MINIMAL FEATURES (has_buy + count_buy):")
        model_minimal = type(model)(**model.get_params())
        
        # Cross-validation
        cv_scores_minimal = cross_val_score(model_minimal, X_minimal_train, y_train, cv=3, 
                                          scoring='neg_mean_squared_error', n_jobs=-1)
        cv_mse_minimal = -cv_scores_minimal.mean()
        
        # Validation
        model_minimal.fit(X_minimal_train, y_train)
        y_val_pred_minimal = model_minimal.predict(X_minimal_val)
        val_mse_minimal = mean_squared_error(y_val, y_val_pred_minimal)
        val_r2_minimal = r2_score(y_val, y_val_pred_minimal)
        
        print(f"     CV MSE: {cv_mse_minimal:.2f}")
        print(f"     Val MSE: {val_mse_minimal:.2f} | R²: {val_r2_minimal:.4f}")
        
        # Performance comparison
        mse_change = ((val_mse_minimal - val_mse_full) / val_mse_full) * 100
        r2_change = ((val_r2_minimal - val_r2_full) / val_r2_full) * 100
        
        print(f"  📈 PERFORMANCE CHANGE:")
        print(f"     MSE change: {mse_change:+.1f}%")
        print(f"     R² change: {r2_change:+.1f}%")
        
        if mse_change < 0:
            print(f"     🎉 MSE improved with minimal features!")
        elif mse_change < 10:
            print(f"     ✅ MSE slightly worse but acceptable")
        else:
            print(f"     ❌ MSE significantly worse")
        
        results.append({
            'model': model_name,
            'full_cv_mse': cv_mse_full,
            'full_val_mse': val_mse_full,
            'full_val_r2': val_r2_full,
            'minimal_cv_mse': cv_mse_minimal,
            'minimal_val_mse': val_mse_minimal,
            'minimal_val_r2': val_r2_minimal,
            'mse_change_percent': mse_change,
            'r2_change_percent': r2_change,
            'trained_full_model': model_full,
            'trained_minimal_model': model_minimal
        })
    
    return results

def analyze_results(results):
    """Sonuçları analiz et"""
    print(f"\n📊 COMPREHENSIVE RESULTS ANALYSIS")
    print("=" * 60)
    
    # Baseline comparison
    baseline_mse = 257.96  # User Segmentation best result
    
    print(f"🎯 Baseline (User Segmentation): {baseline_mse:.2f} MSE")
    print(f"\n📋 RESULTS SUMMARY:")
    
    # Sort by minimal MSE
    results_sorted = sorted(results, key=lambda x: x['minimal_val_mse'])
    
    print(f"\n{'Model':<15} | {'Full MSE':<9} | {'Minimal MSE':<11} | {'Change':<8} | {'vs Baseline':<12}")
    print("-" * 75)
    
    best_minimal_result = None
    best_minimal_mse = float('inf')
    
    for result in results_sorted:
        model = result['model']
        full_mse = result['full_val_mse']
        minimal_mse = result['minimal_val_mse']
        change = result['mse_change_percent']
        vs_baseline = ((minimal_mse - baseline_mse) / baseline_mse) * 100
        
        print(f"{model:<15} | {full_mse:8.2f} | {minimal_mse:10.2f} | {change:+6.1f}% | {vs_baseline:+9.1f}%")
        
        if minimal_mse < best_minimal_mse:
            best_minimal_mse = minimal_mse
            best_minimal_result = result
    
    print(f"\n🏆 BEST MINIMAL MODEL:")
    print(f"   Model: {best_minimal_result['model']}")
    print(f"   MSE: {best_minimal_result['minimal_val_mse']:.2f}")
    print(f"   R²: {best_minimal_result['minimal_val_r2']:.4f}")
    print(f"   vs Full features: {best_minimal_result['mse_change_percent']:+.1f}%")
    print(f"   vs Baseline: {((best_minimal_result['minimal_val_mse'] - baseline_mse) / baseline_mse) * 100:+.1f}%")
    
    # Feature reduction analysis
    feature_reduction = ((48 - 2) / 48) * 100  # 48 -> 2 features
    
    print(f"\n📊 FEATURE REDUCTION ANALYSIS:")
    print(f"   Original features: 48")
    print(f"   Minimal features: 2 (has_buy + count_buy)")
    print(f"   Reduction: {feature_reduction:.1f}% fewer features")
    print(f"   Best performance loss: {best_minimal_result['mse_change_percent']:+.1f}%")
    
    return best_minimal_result

def create_minimal_submission(best_result, X_minimal, y, X_test_minimal, test_features):
    """Minimal features ile submission oluştur"""
    print(f"\n📤 MINIMAL FEATURES SUBMISSION")
    print("=" * 45)
    
    model_name = best_result['model']
    model = best_result['trained_minimal_model']
    
    print(f"✅ Best minimal model: {model_name}")
    print(f"✅ Features: has_buy + count_buy")
    print(f"✅ Expected MSE: {best_result['minimal_val_mse']:.2f}")
    
    # Train on full data with minimal features
    model.fit(X_minimal, y)
    
    # Test predictions
    y_test_pred = model.predict(X_test_minimal)
    y_test_pred = np.clip(y_test_pred, 0, None)
    
    # Submission
    submission = pd.DataFrame({
        'user_session': test_features['user_session'],
        'session_value': y_test_pred
    })
    
    filename = f'MINIMAL_SUBMISSION_{model_name.lower()}_2features.csv'
    submission.to_csv(filename, index=False)
    
    print(f"✅ Minimal submission saved: {filename}")
    print(f"📊 Prediction statistics:")
    print(f"   Count: {len(y_test_pred):,}")
    print(f"   Min: {y_test_pred.min():.2f}")
    print(f"   Max: {y_test_pred.max():.2f}")
    print(f"   Mean: {y_test_pred.mean():.2f}")
    print(f"   Median: {np.median(y_test_pred):.2f}")
    print(f"   Std: {y_test_pred.std():.2f}")
    
    return submission, filename

def main():
    """Ana fonksiyon"""
    print("🚀 Minimal Features Test - has_buy + count_buy ONLY")
    print("=" * 70)
    
    # Features'ları yükle
    train_features, test_features = load_best_features()
    if train_features is None:
        return
    
    # Veri hazırla
    data_result = prepare_data_comparison(train_features, test_features)
    if data_result[0] is None:
        return
    
    X_full, X_minimal, y, X_test_full, X_test_minimal, feature_cols = data_result
    
    # Model performance karşılaştır
    results = compare_model_performance(X_full, X_minimal, y)
    
    # Sonuçları analiz et
    best_result = analyze_results(results)
    
    # Minimal submission oluştur
    submission, filename = create_minimal_submission(
        best_result, X_minimal, y, X_test_minimal, test_features
    )
    
    # Save comparison results
    results_df = pd.DataFrame(results)
    results_df.to_csv('minimal_features_comparison.csv', index=False)
    
    print(f"\n✅ Minimal features test tamamlandı!")
    print(f"📁 Dosyalar:")
    print(f"   - {filename}")
    print(f"   - minimal_features_comparison.csv")
    
    print(f"\n🎯 FINAL CONCLUSION:")
    print(f"   📊 Sadece 2 feature (has_buy + count_buy) ile:")
    print(f"   📈 MSE: {best_result['minimal_val_mse']:.2f}")
    print(f"   📉 Performance loss: {best_result['mse_change_percent']:+.1f}%")
    print(f"   🎪 Feature reduction: 96% fewer features!")
    
    if best_result['mse_change_percent'] < 20:
        print(f"   ✅ Minimal feature set is surprisingly effective!")
    else:
        print(f"   ❌ Significant performance loss with minimal features")

if __name__ == "__main__":
    main()
