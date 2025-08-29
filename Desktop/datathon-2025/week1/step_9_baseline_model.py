#!/usr/bin/env python3
"""
Datathon 2025 - Adım 9: İlk Baseline Model
==========================================

Bu script oluşturulan features'ları kullanarak baseline modeller geliştirir:
- Linear Regression
- Ridge Regression  
- Random Forest
- Model comparison ve evaluation
- Feature importance analizi
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

def load_features():
    """Features'ları yükler"""
    print("📁 Features yükleniyor...")
    
    try:
        train_features = pd.read_csv('train_features.csv')
        test_features = pd.read_csv('test_features.csv')
        
        print("✅ Features başarıyla yüklendi!")
        print(f"   Train: {train_features.shape}")
        print(f"   Test:  {test_features.shape}")
        
        return train_features, test_features
        
    except Exception as e:
        print(f"❌ Features yükleme hatası: {e}")
        return None, None

def prepare_data(train_features, test_features):
    """Model için veri hazırlığı"""
    print("\n🔧 VERİ HAZIRLAMA")
    print("=" * 50)
    
    # Target ve feature columns
    target_col = 'session_value'
    exclude_cols = ['user_session', 'user_id', 'session_value', 'first_event_time', 'last_event_time']
    
    # Ortak feature columns seç (hem train hem test'te olan)
    train_cols = set(train_features.columns)
    test_cols = set(test_features.columns)
    common_cols = train_cols.intersection(test_cols)
    feature_cols = [col for col in common_cols if col not in exclude_cols]
    
    # Sadece numeric features'ları seç (kategorik string'leri exclude et)
    temp_X = train_features[feature_cols]
    numeric_features = temp_X.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = numeric_features
    
    print(f"📊 Kullanılacak features: {len(feature_cols)}")
    print(f"🎯 Target: {target_col}")
    print(f"💡 Train-only features: {len(train_cols - test_cols)}")
    print(f"💡 Numeric features: {len(numeric_features)}")
    
    # Train/Test split için veriyi hazırla
    X = train_features[feature_cols]
    y = train_features[target_col]
    X_test = test_features[feature_cols]
    
    # Missing values kontrolü
    print(f"\n🔍 Missing values kontrolü:")
    train_missing = X.isnull().sum().sum()
    test_missing = X_test.isnull().sum().sum()
    print(f"   Train: {train_missing} missing values")
    print(f"   Test:  {test_missing} missing values")
    
    # Missing values'ları median ile doldur
    if train_missing > 0 or test_missing > 0:
        from sklearn.impute import SimpleImputer
        imputer = SimpleImputer(strategy='median')
        X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)
        X_test = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns, index=X_test.index)
        print("   ✅ Missing values median ile dolduruldu")
    
    # Train/validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=True
    )
    
    print(f"\n📊 Veri split:")
    print(f"   Train: {X_train.shape[0]:,} samples")
    print(f"   Val:   {X_val.shape[0]:,} samples")
    print(f"   Test:  {X_test.shape[0]:,} samples")
    
    return X_train, X_val, y_train, y_val, X_test, feature_cols

def create_baseline_models():
    """Baseline modelleri tanımlar"""
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge (alpha=1.0)': Ridge(alpha=1.0, random_state=42),
        'Ridge (alpha=10.0)': Ridge(alpha=10.0, random_state=42),
        'Lasso (alpha=0.1)': Lasso(alpha=0.1, random_state=42),
        'Random Forest': RandomForestRegressor(
            n_estimators=100, 
            max_depth=10, 
            random_state=42,
            n_jobs=-1
        )
    }
    return models

def evaluate_model(model, X_train, X_val, y_train, y_val, model_name):
    """Model performansını değerlendirir"""
    
    # Model train et
    model.fit(X_train, y_train)
    
    # Predictions
    y_train_pred = model.predict(X_train)
    y_val_pred = model.predict(X_val)
    
    # Metrics
    train_mse = mean_squared_error(y_train, y_train_pred)
    val_mse = mean_squared_error(y_val, y_val_pred)
    train_rmse = np.sqrt(train_mse)
    val_rmse = np.sqrt(val_mse)
    train_mae = mean_absolute_error(y_train, y_train_pred)
    val_mae = mean_absolute_error(y_val, y_val_pred)
    train_r2 = r2_score(y_train, y_train_pred)
    val_r2 = r2_score(y_val, y_val_pred)
    
    results = {
        'model_name': model_name,
        'train_mse': train_mse,
        'val_mse': val_mse,
        'train_rmse': train_rmse,
        'val_rmse': val_rmse,
        'train_mae': train_mae,
        'val_mae': val_mae,
        'train_r2': train_r2,
        'val_r2': val_r2,
        'overfit_ratio': val_mse / train_mse if train_mse > 0 else np.inf
    }
    
    return results, model

def cross_validate_model(model, X, y, model_name, cv=5):
    """Cross validation ile model değerlendirme"""
    
    # MSE için negatif skorları pozitife çevir
    cv_scores = cross_val_score(model, X, y, cv=cv, scoring='neg_mean_squared_error', n_jobs=-1)
    cv_mse_scores = -cv_scores
    
    cv_results = {
        'model_name': model_name,
        'cv_mse_mean': cv_mse_scores.mean(),
        'cv_mse_std': cv_mse_scores.std(),
        'cv_rmse_mean': np.sqrt(cv_mse_scores.mean()),
        'cv_rmse_std': np.sqrt(cv_mse_scores.std())
    }
    
    return cv_results

def feature_importance_analysis(model, feature_cols, model_name):
    """Feature importance analizi"""
    
    if hasattr(model, 'feature_importances_'):
        # Random Forest gibi tree-based modeller
        importances = model.feature_importances_
        feature_importance = pd.DataFrame({
            'feature': feature_cols,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
    elif hasattr(model, 'coef_'):
        # Linear modeller
        coefficients = model.coef_
        feature_importance = pd.DataFrame({
            'feature': feature_cols,
            'importance': np.abs(coefficients)
        }).sort_values('importance', ascending=False)
        
    else:
        return None
    
    print(f"\n🔝 {model_name} - TOP 15 FEATURE IMPORTANCE:")
    for i, (_, row) in enumerate(feature_importance.head(15).iterrows(), 1):
        print(f"   {i:2d}. {row['feature']:<30}: {row['importance']:.6f}")
    
    return feature_importance

def create_visualizations(results_df, y_val, best_predictions, best_model_name):
    """Görselleştirme oluştur"""
    print(f"\n📊 VİZUALİZASYON OLUŞTURULUYOR")
    print("=" * 50)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Baseline Model Results', fontsize=16, fontweight='bold')
    
    # 1. Model comparison - Validation MSE
    axes[0,0].bar(results_df['model_name'], results_df['val_mse'], color='lightblue', alpha=0.7)
    axes[0,0].set_title('Validation MSE Comparison')
    axes[0,0].set_ylabel('MSE')
    axes[0,0].tick_params(axis='x', rotation=45)
    
    # MSE değerlerini bar'ların üstüne yaz
    for i, v in enumerate(results_df['val_mse']):
        axes[0,0].text(i, v, f'{v:.2f}', ha='center', va='bottom')
    
    # 2. Train vs Validation MSE
    x_pos = np.arange(len(results_df))
    width = 0.35
    
    axes[0,1].bar(x_pos - width/2, results_df['train_mse'], width, label='Train MSE', alpha=0.7)
    axes[0,1].bar(x_pos + width/2, results_df['val_mse'], width, label='Val MSE', alpha=0.7)
    axes[0,1].set_title('Train vs Validation MSE')
    axes[0,1].set_ylabel('MSE')
    axes[0,1].set_xticks(x_pos)
    axes[0,1].set_xticklabels(results_df['model_name'], rotation=45)
    axes[0,1].legend()
    
    # 3. R² Scores
    axes[1,0].bar(results_df['model_name'], results_df['val_r2'], color='lightgreen', alpha=0.7)
    axes[1,0].set_title('Validation R² Scores')
    axes[1,0].set_ylabel('R²')
    axes[1,0].tick_params(axis='x', rotation=45)
    
    # R² değerlerini bar'ların üstüne yaz
    for i, v in enumerate(results_df['val_r2']):
        axes[1,0].text(i, v, f'{v:.3f}', ha='center', va='bottom')
    
    # 4. Best model - Actual vs Predicted
    axes[1,1].scatter(y_val, best_predictions, alpha=0.5, s=1)
    axes[1,1].plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()], 'r--', lw=2)
    axes[1,1].set_xlabel('Actual')
    axes[1,1].set_ylabel('Predicted')
    axes[1,1].set_title(f'Best Model: {best_model_name}\\nActual vs Predicted')
    
    # R² ve MSE bilgisini ekle
    best_r2 = r2_score(y_val, best_predictions)
    best_mse = mean_squared_error(y_val, best_predictions)
    axes[1,1].text(0.05, 0.95, f'R² = {best_r2:.3f}\\nMSE = {best_mse:.2f}', 
                   transform=axes[1,1].transAxes, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig('baseline_model_results.png', dpi=300, bbox_inches='tight')
    print("✅ Görselleştirme kaydedildi: baseline_model_results.png")
    plt.close()

def generate_submission(best_model, X_test, test_features):
    """Submission dosyası oluştur"""
    print(f"\n📤 SUBMİSSİON OLUŞTURULUYOR")
    print("=" * 50)
    
    # Test predictions
    test_predictions = best_model.predict(X_test)
    
    # Submission DataFrame
    submission = pd.DataFrame({
        'user_session': test_features['user_session'],
        'session_value': test_predictions
    })
    
    # Negatif değerleri 0 yap
    submission['session_value'] = submission['session_value'].clip(lower=0)
    
    # Kaydet
    submission.to_csv('baseline_submission.csv', index=False)
    
    print(f"✅ Submission kaydedildi: baseline_submission.csv")
    print(f"   Shape: {submission.shape}")
    print(f"   Session Value Stats:")
    print(f"      Min:  {submission['session_value'].min():.2f}")
    print(f"      Max:  {submission['session_value'].max():.2f}")
    print(f"      Mean: {submission['session_value'].mean():.2f}")
    print(f"      Std:  {submission['session_value'].std():.2f}")
    
    return submission

def main():
    """Ana fonksiyon"""
    print("🚀 Datathon 2025 - Baseline Model Development")
    print("=" * 70)
    
    # Features yükle
    train_features, test_features = load_features()
    if train_features is None:
        return
    
    # Veri hazırla
    X_train, X_val, y_train, y_val, X_test, feature_cols = prepare_data(train_features, test_features)
    
    # Modelleri tanımla
    models = create_baseline_models()
    
    print(f"\n🤖 MODEL EVALUATION")
    print("=" * 70)
    
    results = []
    cv_results = []
    trained_models = {}
    
    # Her modeli değerlendir
    for model_name, model in models.items():
        print(f"\n🔄 {model_name} değerlendiriliyor...")
        
        # Train/Validation evaluation
        result, trained_model = evaluate_model(model, X_train, X_val, y_train, y_val, model_name)
        results.append(result)
        trained_models[model_name] = trained_model
        
        # Cross validation
        cv_result = cross_validate_model(model, X_train, y_train, model_name)
        cv_results.append(cv_result)
        
        print(f"   Val MSE: {result['val_mse']:.4f} | Val R²: {result['val_r2']:.4f}")
        print(f"   CV MSE:  {cv_result['cv_mse_mean']:.4f} ± {cv_result['cv_mse_std']:.4f}")
    
    # Results DataFrame
    results_df = pd.DataFrame(results)
    cv_results_df = pd.DataFrame(cv_results)
    
    # Sonuçları göster
    print(f"\n📊 DETAYLI SONUÇLAR")
    print("=" * 70)
    print(f"{'Model':<20} {'Val MSE':<10} {'Val RMSE':<10} {'Val R²':<10} {'Overfit':<10}")
    print("-" * 70)
    for _, row in results_df.iterrows():
        print(f"{row['model_name']:<20} {row['val_mse']:<10.4f} {row['val_rmse']:<10.4f} {row['val_r2']:<10.4f} {row['overfit_ratio']:<10.2f}")
    
    # En iyi modeli seç (en düşük validation MSE)
    best_idx = results_df['val_mse'].idxmin()
    best_model_name = results_df.loc[best_idx, 'model_name']
    best_model = trained_models[best_model_name]
    best_mse = results_df.loc[best_idx, 'val_mse']
    
    print(f"\n🏆 EN İYİ MODEL: {best_model_name}")
    print(f"   Validation MSE: {best_mse:.4f}")
    print(f"   Validation RMSE: {np.sqrt(best_mse):.4f}")
    print(f"   Validation R²: {results_df.loc[best_idx, 'val_r2']:.4f}")
    
    # Feature importance analizi
    feature_importance = feature_importance_analysis(best_model, feature_cols, best_model_name)
    
    # En iyi modelin predictions'ını al
    best_predictions = best_model.predict(X_val)
    
    # Görselleştirme
    create_visualizations(results_df, y_val, best_predictions, best_model_name)
    
    # Submission oluştur
    submission = generate_submission(best_model, X_test, test_features)
    
    # Sonuçları kaydet
    results_df.to_csv('baseline_results.csv', index=False)
    cv_results_df.to_csv('baseline_cv_results.csv', index=False)
    
    if feature_importance is not None:
        feature_importance.to_csv('baseline_feature_importance.csv', index=False)
    
    print(f"\n✅ Baseline model development tamamlandı!")
    print(f"📁 Oluşturulan dosyalar:")
    print(f"   - baseline_submission.csv")
    print(f"   - baseline_results.csv")
    print(f"   - baseline_cv_results.csv")
    print(f"   - baseline_feature_importance.csv")
    print(f"   - baseline_model_results.png")

if __name__ == "__main__":
    main()
