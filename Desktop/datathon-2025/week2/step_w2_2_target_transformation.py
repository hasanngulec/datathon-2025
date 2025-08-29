#!/usr/bin/env python3
"""
Datathon 2025 - Week 2, Adım 2: Target Transformation (Log1p)
=============================================================

Bu script log1p dönüşümü ile session_value'yu normalize eder
ve modeli bu transformed target ile retrain eder.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

def load_data():
    """Features yükle"""
    print("📁 Features yükleniyor...")
    
    train_features = pd.read_csv('train_features.csv')
    test_features = pd.read_csv('test_features.csv')
    
    print(f"✅ Train: {train_features.shape}")
    print(f"✅ Test: {test_features.shape}")
    
    return train_features, test_features

def prepare_data(train_features):
    """Veri hazırlama"""
    print("\n🔧 VERİ HAZIRLAMA")
    print("=" * 40)
    
    # Features seç
    exclude_cols = ['user_session', 'user_id', 'session_value', 'first_event_time', 'last_event_time']
    temp_X = train_features[[col for col in train_features.columns if col not in exclude_cols]]
    feature_cols = temp_X.select_dtypes(include=[np.number]).columns.tolist()
    
    X = train_features[feature_cols]
    y = train_features['session_value']
    
    # Missing values check
    if X.isnull().sum().sum() > 0:
        from sklearn.impute import SimpleImputer
        imputer = SimpleImputer(strategy='median')
        X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)
    
    return X, y, feature_cols

def apply_log_transformation(y):
    """Log1p transformation uygula"""
    print(f"\n📊 LOG1P TRANSFORMATION")
    print("=" * 40)
    
    # Original stats
    print(f"Original target stats:")
    print(f"   Mean: {y.mean():.2f}")
    print(f"   Std: {y.std():.2f}")
    print(f"   Skewness: {y.skew():.3f}")
    print(f"   Min: {y.min():.2f}, Max: {y.max():.2f}")
    
    # Apply log1p transformation
    y_log = np.log1p(y)
    
    # Transformed stats
    print(f"\nLog1p transformed stats:")
    print(f"   Mean: {y_log.mean():.2f}")
    print(f"   Std: {y_log.std():.2f}")
    print(f"   Skewness: {y_log.skew():.3f}")
    print(f"   Min: {y_log.min():.2f}, Max: {y_log.max():.2f}")
    
    skewness_improvement = abs(y.skew()) - abs(y_log.skew())
    print(f"\n✅ Skewness improvement: {skewness_improvement:.3f}")
    
    return y_log

def train_models_with_transformation(X, y_original, y_log):
    """Original ve log-transformed target ile modelleri train et"""
    print(f"\n🤖 MODEL TRAINING - COMPARISON")
    print("=" * 50)
    
    # Train/validation split
    X_train, X_val, y_orig_train, y_orig_val = train_test_split(X, y_original, test_size=0.2, random_state=42)
    _, _, y_log_train, y_log_val = train_test_split(X, y_log, test_size=0.2, random_state=42)
    
    models = {
        'RandomForest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
        'Ridge': Ridge(alpha=10.0, random_state=42)
    }
    
    results = []
    
    for model_name, model in models.items():
        print(f"\n🔄 {model_name}:")
        
        # Original target ile train
        model_orig = model.__class__(**model.get_params())
        model_orig.fit(X_train, y_orig_train)
        y_orig_pred = model_orig.predict(X_val)
        
        orig_mse = mean_squared_error(y_orig_val, y_orig_pred)
        orig_r2 = r2_score(y_orig_val, y_orig_pred)
        
        # Log-transformed target ile train
        model_log = model.__class__(**model.get_params())
        model_log.fit(X_train, y_log_train)
        y_log_pred = model_log.predict(X_val)
        
        # Log predictions'ı original scale'e çevir
        y_pred_original_scale = np.expm1(y_log_pred)
        
        log_mse = mean_squared_error(y_orig_val, y_pred_original_scale)
        log_r2 = r2_score(y_orig_val, y_pred_original_scale)
        
        # Sonuçları göster
        print(f"   Original target:")
        print(f"      MSE: {orig_mse:.2f}")
        print(f"      R²:  {orig_r2:.4f}")
        
        print(f"   Log-transformed target:")
        print(f"      MSE: {log_mse:.2f}")
        print(f"      R²:  {log_r2:.4f}")
        
        improvement = (orig_mse - log_mse) / orig_mse * 100
        print(f"   ✅ Improvement: {improvement:.1f}%")
        
        results.append({
            'model': model_name,
            'original_mse': orig_mse,
            'original_r2': orig_r2,
            'log_mse': log_mse,
            'log_r2': log_r2,
            'improvement_pct': improvement,
            'trained_model': model_log
        })
    
    return results

def create_submission_with_log_transform(best_model, X_train, y_log_train, test_features, feature_cols):
    """Log-transformed model ile submission oluştur"""
    print(f"\n📤 SUBMISSION - LOG TRANSFORM")
    print("=" * 40)
    
    # Ortak features seç (hem train hem test'te olan)
    test_cols = set(test_features.columns)
    common_features = [col for col in feature_cols if col in test_cols]
    
    print(f"   Ortak features: {len(common_features)}/{len(feature_cols)}")
    
    # Test features hazırla
    X_test = test_features[common_features]
    X_train_common = X_train[common_features]
    
    if X_test.isnull().sum().sum() > 0:
        from sklearn.impute import SimpleImputer
        imputer = SimpleImputer(strategy='median')
        X_test = pd.DataFrame(imputer.fit_transform(X_test), columns=X_test.columns, index=X_test.index)
    
    # Final model train et (ortak features ile)
    best_model.fit(X_train_common, y_log_train)
    
    # Test predictions (log scale)
    y_test_log_pred = best_model.predict(X_test)
    
    # Original scale'e çevir
    y_test_pred = np.expm1(y_test_log_pred)
    
    # Negatif değerleri 0 yap
    y_test_pred = np.clip(y_test_pred, 0, None)
    
    # Submission DataFrame
    submission = pd.DataFrame({
        'user_session': test_features['user_session'],
        'session_value': y_test_pred
    })
    
    submission.to_csv('log_transformed_submission.csv', index=False)
    
    print(f"✅ Submission kaydedildi: log_transformed_submission.csv")
    print(f"   Prediction stats:")
    print(f"      Min:  {y_test_pred.min():.2f}")
    print(f"      Max:  {y_test_pred.max():.2f}")
    print(f"      Mean: {y_test_pred.mean():.2f}")
    print(f"      Std:  {y_test_pred.std():.2f}")
    
    return submission

def main():
    """Ana fonksiyon"""
    print("🚀 Week 2 - Adım 2: Target Transformation (Log1p)")
    print("=" * 60)
    
    # Veri yükle
    train_features, test_features = load_data()
    
    # Veri hazırla
    X, y_original, feature_cols = prepare_data(train_features)
    
    # Log1p transformation
    y_log = apply_log_transformation(y_original)
    
    # Model comparison
    results = train_models_with_transformation(X, y_original, y_log)
    
    # En iyi modeli seç
    best_result = min(results, key=lambda x: x['log_mse'])
    best_model = best_result['trained_model']
    
    print(f"\n🏆 EN İYİ MODEL: {best_result['model']}")
    print(f"   MSE improvement: {best_result['improvement_pct']:.1f}%")
    print(f"   Final MSE: {best_result['log_mse']:.2f}")
    print(f"   Final R²: {best_result['log_r2']:.4f}")
    
    # Submission oluştur
    submission = create_submission_with_log_transform(
        best_model, X, y_log, test_features, feature_cols
    )
    
    # Sonuçları kaydet
    results_df = pd.DataFrame(results)
    results_df.to_csv('log_transformation_results.csv', index=False)
    
    print(f"\n✅ Log1p transformation tamamlandı!")
    print(f"📁 Dosyalar:")
    print(f"   - log_transformed_submission.csv")
    print(f"   - log_transformation_results.csv")

if __name__ == "__main__":
    main()
