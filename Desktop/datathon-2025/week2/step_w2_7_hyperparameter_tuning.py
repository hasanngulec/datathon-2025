#!/usr/bin/env python3
"""
Datathon 2025 - Week 2, Adım 7: Hyperparameter Tuning
=====================================================

Bu script RandomForest ve diğer modellerin hyperparameter tuning'ini yapar:
- RandomForest optimal parameters
- Ridge regression tuning
- GridSearch ve RandomizedSearch
- Cross-validation based optimization
- En iyi model seçimi
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import (
    train_test_split, GridSearchCV, RandomizedSearchCV, 
    cross_val_score, validation_curve
)
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

def load_best_features():
    """En iyi performing features'ı yükle (User Segmentation)"""
    print("📁 En iyi features yükleniyor...")
    
    try:
        # User segmentation features (best so far: MSE=257.96)
        train_features = pd.read_csv('train_features.csv')
        test_features = pd.read_csv('test_features.csv')
        
        print(f"✅ Train: {train_features.shape}")
        print(f"✅ Test: {test_features.shape}")
        print("💡 User segmentation features kullanılacak (best MSE: 257.96)")
        
        return train_features, test_features
        
    except FileNotFoundError:
        print("❌ User segmentation features bulunamadı!")
        return None, None

def prepare_data_for_tuning(train_features, test_features):
    """Hyperparameter tuning için veri hazırlama"""
    print("\n🔧 VERİ HAZIRLAMA - HYPERPARAMETER TUNING")
    print("=" * 60)
    
    # Common features seç
    exclude_cols = ['user_session', 'user_id', 'session_value', 'first_event_time', 'last_event_time']
    
    train_cols = set(train_features.columns)
    test_cols = set(test_features.columns)
    common_cols = train_cols.intersection(test_cols)
    
    feature_cols = [col for col in common_cols if col not in exclude_cols]
    feature_cols = [col for col in feature_cols if train_features[col].dtype in ['int64', 'float64']]
    
    X = train_features[feature_cols]
    y = train_features['session_value']
    X_test = test_features[feature_cols]
    
    # Missing values check
    if X.isnull().sum().sum() > 0 or X_test.isnull().sum().sum() > 0:
        from sklearn.impute import SimpleImputer
        imputer = SimpleImputer(strategy='median')
        X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)
        X_test = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns, index=X_test.index)
    
    print(f"📊 Features: {len(feature_cols)}")
    print(f"📏 Train samples: {len(X):,}")
    print(f"📏 Test samples: {len(X_test):,}")
    
    return X, y, X_test, feature_cols

def tune_random_forest(X, y, cv=3):
    """RandomForest hyperparameter tuning"""
    print(f"\n🌲 RANDOM FOREST HYPERPARAMETER TUNING")
    print("=" * 60)
    
    # Parameter grids - start with coarse then fine-tune
    print("🔍 Phase 1: Coarse grid search...")
    
    # Coarse grid
    coarse_param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [8, 12, 16, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2', 0.3, 0.5]
    }
    
    # RandomizedSearch for efficiency
    rf_random = RandomizedSearchCV(
        RandomForestRegressor(random_state=42, n_jobs=-1),
        param_distributions=coarse_param_grid,
        n_iter=50,  # 50 random combinations
        cv=cv,
        scoring='neg_mean_squared_error',
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    
    rf_random.fit(X, y)
    
    print(f"✅ Best coarse parameters: {rf_random.best_params_}")
    print(f"✅ Best coarse MSE: {-rf_random.best_score_:.2f}")
    
    # Fine-tuning around best parameters
    print(f"\n🔍 Phase 2: Fine-tuning around best parameters...")
    
    best_params = rf_random.best_params_
    
    # Create fine grid around best parameters
    fine_param_grid = {}
    
    # Fine-tune n_estimators
    best_n_est = best_params['n_estimators']
    fine_param_grid['n_estimators'] = [
        max(50, best_n_est - 50), 
        best_n_est, 
        best_n_est + 50, 
        best_n_est + 100
    ]
    
    # Fine-tune max_depth
    if best_params['max_depth'] is not None:
        best_depth = best_params['max_depth']
        fine_param_grid['max_depth'] = [
            max(5, best_depth - 2),
            best_depth,
            best_depth + 2,
            best_depth + 4
        ]
    else:
        fine_param_grid['max_depth'] = [12, 16, 20, None]
    
    # Fine-tune min_samples_split
    best_split = best_params['min_samples_split']
    fine_param_grid['min_samples_split'] = [
        max(2, best_split - 2),
        best_split,
        best_split + 2,
        best_split + 5
    ]
    
    # Keep best max_features
    fine_param_grid['max_features'] = [best_params['max_features']]
    fine_param_grid['min_samples_leaf'] = [best_params['min_samples_leaf']]
    
    rf_grid = GridSearchCV(
        RandomForestRegressor(random_state=42, n_jobs=-1),
        param_grid=fine_param_grid,
        cv=cv,
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=1
    )
    
    rf_grid.fit(X, y)
    
    print(f"✅ Best fine parameters: {rf_grid.best_params_}")
    print(f"✅ Best fine MSE: {-rf_grid.best_score_:.2f}")
    
    return rf_grid.best_estimator_, rf_grid.best_params_, -rf_grid.best_score_

def tune_ridge_regression(X, y, cv=3):
    """Ridge regression hyperparameter tuning"""
    print(f"\n📏 RIDGE REGRESSION HYPERPARAMETER TUNING")
    print("=" * 60)
    
    # Alpha values to test (wider range)
    alpha_range = np.logspace(-3, 3, 50)  # 0.001 to 1000
    
    param_grid = {
        'alpha': alpha_range,
        'solver': ['auto', 'svd', 'cholesky', 'lsqr', 'saga']
    }
    
    ridge_grid = GridSearchCV(
        Ridge(random_state=42),
        param_grid=param_grid,
        cv=cv,
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=1
    )
    
    ridge_grid.fit(X, y)
    
    print(f"✅ Best Ridge parameters: {ridge_grid.best_params_}")
    print(f"✅ Best Ridge MSE: {-ridge_grid.best_score_:.2f}")
    
    return ridge_grid.best_estimator_, ridge_grid.best_params_, -ridge_grid.best_score_

def analyze_validation_curves(X, y, best_rf_params):
    """Validation curves ile parameter analysis"""
    print(f"\n📊 VALIDATION CURVES ANALYSIS")
    print("=" * 50)
    
    # n_estimators validation curve
    print("🔍 n_estimators validation curve...")
    n_est_range = np.arange(50, 301, 25)
    
    train_scores, val_scores = validation_curve(
        RandomForestRegressor(
            max_depth=best_rf_params['max_depth'],
            min_samples_split=best_rf_params['min_samples_split'],
            min_samples_leaf=best_rf_params['min_samples_leaf'],
            max_features=best_rf_params['max_features'],
            random_state=42,
            n_jobs=-1
        ),
        X, y,
        param_name='n_estimators',
        param_range=n_est_range,
        cv=3,
        scoring='neg_mean_squared_error',
        n_jobs=-1
    )
    
    # Convert to positive MSE
    train_mse_mean = -train_scores.mean(axis=1)
    train_mse_std = train_scores.std(axis=1)
    val_mse_mean = -val_scores.mean(axis=1)
    val_mse_std = val_scores.std(axis=1)
    
    # Find optimal n_estimators (minimum validation MSE)
    optimal_idx = np.argmin(val_mse_mean)
    optimal_n_est = n_est_range[optimal_idx]
    optimal_mse = val_mse_mean[optimal_idx]
    
    print(f"📊 Optimal n_estimators: {optimal_n_est} (MSE: {optimal_mse:.2f})")
    
    # Plot validation curve
    plt.figure(figsize=(10, 6))
    plt.plot(n_est_range, train_mse_mean, 'bo-', label='Training MSE')
    plt.fill_between(n_est_range, train_mse_mean - train_mse_std, 
                     train_mse_mean + train_mse_std, alpha=0.1)
    plt.plot(n_est_range, val_mse_mean, 'ro-', label='Validation MSE')
    plt.fill_between(n_est_range, val_mse_mean - val_mse_std, 
                     val_mse_mean + val_mse_std, alpha=0.1)
    plt.axvline(x=optimal_n_est, color='green', linestyle='--', 
                label=f'Optimal: {optimal_n_est}')
    plt.xlabel('n_estimators')
    plt.ylabel('MSE')
    plt.title('RandomForest: n_estimators Validation Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('rf_n_estimators_validation_curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("✅ Validation curve saved: rf_n_estimators_validation_curve.png")
    
    return optimal_n_est

def compare_tuned_models(best_rf, best_ridge, X, y, X_test):
    """Tuned modelleri karşılaştır"""
    print(f"\n🏆 TUNED MODELS COMPARISON")
    print("=" * 50)
    
    # Train/validation split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    models = {
        'Tuned RandomForest': best_rf,
        'Tuned Ridge': best_ridge
    }
    
    results = []
    
    for model_name, model in models.items():
        print(f"\n🔄 {model_name}:")
        
        # Train and evaluate
        model.fit(X_train, y_train)
        
        # Train predictions
        y_train_pred = model.predict(X_train)
        train_mse = mean_squared_error(y_train, y_train_pred)
        train_r2 = r2_score(y_train, y_train_pred)
        
        # Validation predictions
        y_val_pred = model.predict(X_val)
        val_mse = mean_squared_error(y_val, y_val_pred)
        val_r2 = r2_score(y_val, y_val_pred)
        
        # Overfitting ratio
        overfit_ratio = val_mse / train_mse
        
        print(f"   Train MSE: {train_mse:.2f} | R²: {train_r2:.4f}")
        print(f"   Valid MSE: {val_mse:.2f} | R²: {val_r2:.4f}")
        print(f"   Overfit ratio: {overfit_ratio:.2f}")
        
        results.append({
            'model': model_name,
            'train_mse': train_mse,
            'val_mse': val_mse,
            'train_r2': train_r2,
            'val_r2': val_r2,
            'overfit_ratio': overfit_ratio,
            'trained_model': model
        })
    
    # Best model seç
    best_result = min(results, key=lambda x: x['val_mse'])
    
    print(f"\n🥇 BEST TUNED MODEL: {best_result['model']}")
    print(f"   Validation MSE: {best_result['val_mse']:.2f}")
    print(f"   Validation R²: {best_result['val_r2']:.4f}")
    print(f"   Overfitting: {best_result['overfit_ratio']:.2f}x")
    
    return results, best_result

def create_final_tuned_submission(best_model, X, y, X_test, test_features):
    """Final tuned model ile submission"""
    print(f"\n📤 FINAL TUNED SUBMISSION")
    print("=" * 40)
    
    # Full training data ile final model
    best_model.fit(X, y)
    
    # Test predictions
    y_test_pred = best_model.predict(X_test)
    y_test_pred = np.clip(y_test_pred, 0, None)
    
    # Submission
    submission = pd.DataFrame({
        'user_session': test_features['user_session'],
        'session_value': y_test_pred
    })
    
    submission.to_csv('hyperparameter_tuned_submission.csv', index=False)
    
    print(f"✅ Submission saved: hyperparameter_tuned_submission.csv")
    print(f"📊 Prediction stats:")
    print(f"   Min: {y_test_pred.min():.2f}")
    print(f"   Max: {y_test_pred.max():.2f}")
    print(f"   Mean: {y_test_pred.mean():.2f}")
    print(f"   Std: {y_test_pred.std():.2f}")
    
    return submission

def main():
    """Ana fonksiyon"""
    print("🚀 Week 2 - Adım 7: Hyperparameter Tuning")
    print("=" * 70)
    
    # En iyi features'ı yükle
    train_features, test_features = load_best_features()
    if train_features is None:
        return
    
    # Veri hazırla
    X, y, X_test, feature_cols = prepare_data_for_tuning(train_features, test_features)
    
    # RandomForest tuning
    best_rf, best_rf_params, best_rf_mse = tune_random_forest(X, y, cv=3)
    
    # Ridge tuning
    best_ridge, best_ridge_params, best_ridge_mse = tune_ridge_regression(X, y, cv=3)
    
    # Validation curves analysis
    optimal_n_est = analyze_validation_curves(X, y, best_rf_params)
    
    # Update RF with optimal n_estimators if different
    if optimal_n_est != best_rf_params['n_estimators']:
        print(f"\n🔄 Updating RandomForest with optimal n_estimators: {optimal_n_est}")
        best_rf_params['n_estimators'] = optimal_n_est
        best_rf = RandomForestRegressor(**best_rf_params, random_state=42, n_jobs=-1)
    
    # Compare tuned models
    results, best_result = compare_tuned_models(best_rf, best_ridge, X, y, X_test)
    
    # Final submission
    submission = create_final_tuned_submission(
        best_result['trained_model'], X, y, X_test, test_features
    )
    
    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv('hyperparameter_tuning_results.csv', index=False)
    
    # Save best parameters
    best_params_info = {
        'RandomForest': best_rf_params,
        'Ridge': best_ridge_params,
        'Best_Model': best_result['model'],
        'Best_MSE': best_result['val_mse']
    }
    
    import json
    with open('best_hyperparameters.json', 'w') as f:
        # Convert numpy types to native Python types for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj
        
        json_params = {}
        for key, value in best_params_info.items():
            if isinstance(value, dict):
                json_params[key] = {k: convert_numpy(v) for k, v in value.items()}
            else:
                json_params[key] = convert_numpy(value)
        
        json.dump(json_params, f, indent=2)
    
    print(f"\n✅ Hyperparameter tuning tamamlandı!")
    print(f"📁 Dosyalar:")
    print(f"   - hyperparameter_tuned_submission.csv")
    print(f"   - hyperparameter_tuning_results.csv")
    print(f"   - best_hyperparameters.json")
    print(f"   - rf_n_estimators_validation_curve.png")
    
    print(f"\n🎯 PERFORMANCE SUMMARY:")
    print(f"   RandomForest MSE: {best_rf_mse:.2f}")
    print(f"   Ridge MSE: {best_ridge_mse:.2f}")
    print(f"   Best Model: {best_result['model']}")
    print(f"   Best MSE: {best_result['val_mse']:.2f}")

if __name__ == "__main__":
    main()
