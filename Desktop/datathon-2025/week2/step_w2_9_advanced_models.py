#!/usr/bin/env python3
"""
Datathon 2025 - Week 2, Adım 9: Advanced Models
==============================================

Bu script advanced gradient boosting modelleri test eder:
- XGBoost
- LightGBM  
- CatBoost
- User Segmentation features ile (en iyi: 257.96 MSE)
- Default parameters vs tuned parameters
- Cross-validation ile robust evaluation
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
import warnings
warnings.filterwarnings('ignore')

# Advanced models
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

try:
    import catboost as cb
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False

def install_advanced_models():
    """Advanced model kütüphanelerini yükle"""
    print("📦 ADVANCED MODELS INSTALLATION CHECK")
    print("=" * 50)
    
    libraries_to_install = []
    
    if not XGBOOST_AVAILABLE:
        print("❌ XGBoost not found")
        libraries_to_install.append("xgboost")
    else:
        print("✅ XGBoost available")
    
    if not LIGHTGBM_AVAILABLE:
        print("❌ LightGBM not found")  
        libraries_to_install.append("lightgbm")
    else:
        print("✅ LightGBM available")
    
    if not CATBOOST_AVAILABLE:
        print("❌ CatBoost not found")
        libraries_to_install.append("catboost")
    else:
        print("✅ CatBoost available")
    
    if libraries_to_install:
        print(f"\n🔧 Installing missing libraries: {libraries_to_install}")
        import subprocess
        import sys
        
        for lib in libraries_to_install:
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", lib])
                print(f"✅ {lib} installed successfully")
            except Exception as e:
                print(f"❌ Failed to install {lib}: {e}")
        
        print("\n🔄 Please restart the script after installation!")
        return False
    
    return True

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

def prepare_data_for_advanced_models(train_features, test_features):
    """Advanced models için veri hazırlama"""
    print("\n🔧 VERİ HAZIRLAMA - ADVANCED MODELS")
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

def create_advanced_models():
    """Advanced modelleri oluştur"""
    print(f"\n🚀 ADVANCED MODELS OLUŞTURMA")
    print("=" * 50)
    
    models = {}
    
    # XGBoost
    if XGBOOST_AVAILABLE:
        models.update({
            'xgb_default': xgb.XGBRegressor(random_state=42, n_jobs=-1, verbosity=0),
            'xgb_conservative': xgb.XGBRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
                verbosity=0
            ),
            'xgb_aggressive': xgb.XGBRegressor(
                n_estimators=200,
                max_depth=8,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=42,
                n_jobs=-1,
                verbosity=0
            )
        })
        print("✅ XGBoost models added (3 variants)")
    
    # LightGBM
    if LIGHTGBM_AVAILABLE:
        models.update({
            'lgb_default': lgb.LGBMRegressor(random_state=42, n_jobs=-1, verbosity=-1),
            'lgb_conservative': lgb.LGBMRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
                verbosity=-1
            ),
            'lgb_aggressive': lgb.LGBMRegressor(
                n_estimators=200,
                max_depth=8,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=42,
                n_jobs=-1,
                verbosity=-1
            )
        })
        print("✅ LightGBM models added (3 variants)")
    
    # CatBoost
    if CATBOOST_AVAILABLE:
        models.update({
            'cat_default': cb.CatBoostRegressor(random_state=42, verbose=False),
            'cat_conservative': cb.CatBoostRegressor(
                iterations=100,
                depth=6,
                learning_rate=0.1,
                random_state=42,
                verbose=False
            ),
            'cat_aggressive': cb.CatBoostRegressor(
                iterations=200,
                depth=8,
                learning_rate=0.05,
                random_state=42,
                verbose=False
            )
        })
        print("✅ CatBoost models added (3 variants)")
    
    # Baseline for comparison
    from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
    models.update({
        'rf_baseline': RandomForestRegressor(random_state=42, n_jobs=-1),
        'extra_baseline': ExtraTreesRegressor(random_state=42, n_jobs=-1)
    })
    print("✅ Baseline models added (RF, ExtraTrees)")
    
    print(f"\n📊 Total models: {len(models)}")
    for name, model in models.items():
        print(f"   🔸 {name}: {type(model).__name__}")
    
    return models

def evaluate_advanced_models(models, X, y, cv=3):
    """Advanced modelleri değerlendir"""
    print(f"\n📊 ADVANCED MODELS EVALUATION")
    print("=" * 50)
    
    results = []
    
    # Train/validation split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    for name, model in models.items():
        print(f"\n🔄 {name}:")
        
        try:
            # Cross-validation score
            cv_scores = cross_val_score(model, X_train, y_train, cv=cv, 
                                      scoring='neg_mean_squared_error', n_jobs=-1)
            cv_mse = -cv_scores.mean()
            cv_std = cv_scores.std()
            
            # Validation score
            model.fit(X_train, y_train)
            y_val_pred = model.predict(X_val)
            val_mse = mean_squared_error(y_val, y_val_pred)
            val_r2 = r2_score(y_val, y_val_pred)
            
            # Train score for overfitting check
            y_train_pred = model.predict(X_train)
            train_mse = mean_squared_error(y_train, y_train_pred)
            overfit_ratio = val_mse / train_mse
            
            print(f"   CV MSE: {cv_mse:.2f} ± {cv_std:.2f}")
            print(f"   Train MSE: {train_mse:.2f}")
            print(f"   Val MSE: {val_mse:.2f} | R²: {val_r2:.4f}")
            print(f"   Overfit ratio: {overfit_ratio:.2f}")
            
            results.append({
                'model_name': name,
                'model': model,
                'cv_mse': cv_mse,
                'cv_std': cv_std,
                'train_mse': train_mse,
                'val_mse': val_mse,
                'val_r2': val_r2,
                'overfit_ratio': overfit_ratio,
                'trained_model': model
            })
            
        except Exception as e:
            print(f"   ❌ Error: {e}")
            continue
    
    # Sort by validation MSE
    results = sorted(results, key=lambda x: x['val_mse'])
    
    print(f"\n🏆 ADVANCED MODELS RANKING:")
    for i, result in enumerate(results, 1):
        model_type = "🚀" if any(x in result['model_name'] for x in ['xgb', 'lgb', 'cat']) else "🔧"
        print(f"   {i:2d}. {model_type} {result['model_name']:20s} | MSE: {result['val_mse']:6.2f} | R²: {result['val_r2']:.4f} | Overfit: {result['overfit_ratio']:.2f}x")
    
    return results

def hyperparameter_tuning_best_advanced(best_result, X, y):
    """En iyi advanced model için hyperparameter tuning"""
    print(f"\n🎯 HYPERPARAMETER TUNING: {best_result['model_name']}")
    print("=" * 60)
    
    model_name = best_result['model_name']
    
    if 'xgb' in model_name and XGBOOST_AVAILABLE:
        param_grid = {
            'n_estimators': [100, 150, 200],
            'max_depth': [4, 6, 8],
            'learning_rate': [0.05, 0.1, 0.15],
            'subsample': [0.8, 0.9, 1.0],
            'colsample_bytree': [0.8, 0.9, 1.0]
        }
        base_model = xgb.XGBRegressor(random_state=42, n_jobs=-1, verbosity=0)
        
    elif 'lgb' in model_name and LIGHTGBM_AVAILABLE:
        param_grid = {
            'n_estimators': [100, 150, 200],
            'max_depth': [4, 6, 8],
            'learning_rate': [0.05, 0.1, 0.15],
            'subsample': [0.8, 0.9, 1.0],
            'colsample_bytree': [0.8, 0.9, 1.0]
        }
        base_model = lgb.LGBMRegressor(random_state=42, n_jobs=-1, verbosity=-1)
        
    elif 'cat' in model_name and CATBOOST_AVAILABLE:
        param_grid = {
            'iterations': [100, 150, 200],
            'depth': [4, 6, 8],
            'learning_rate': [0.05, 0.1, 0.15]
        }
        base_model = cb.CatBoostRegressor(random_state=42, verbose=False)
        
    else:
        print("❌ Advanced model bulunamadı ya da mevcut değil")
        return best_result
    
    print(f"🔍 Grid search parameters: {len(param_grid)} dims")
    
    # RandomizedSearch for efficiency
    from sklearn.model_selection import RandomizedSearchCV
    
    random_search = RandomizedSearchCV(
        base_model,
        param_distributions=param_grid,
        n_iter=20,  # 20 random combinations
        cv=3,
        scoring='neg_mean_squared_error',
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    
    random_search.fit(X, y)
    
    print(f"✅ Best parameters: {random_search.best_params_}")
    print(f"✅ Best CV MSE: {-random_search.best_score_:.2f}")
    
    # Update result with tuned model
    tuned_result = best_result.copy()
    tuned_result['model'] = random_search.best_estimator_
    tuned_result['model_name'] = f"{model_name}_tuned"
    tuned_result['cv_mse'] = -random_search.best_score_
    tuned_result['best_params'] = random_search.best_params_
    
    return tuned_result

def compare_with_baseline(results):
    """Baseline ile karşılaştır"""
    print(f"\n📊 BASELINE COMPARISON")
    print("=" * 40)
    
    baseline_mse = 257.96  # User Segmentation best result
    
    print(f"🎯 Target: Beat User Segmentation MSE = {baseline_mse:.2f}")
    print(f"\n📈 Advanced Models Performance:")
    
    improvements = []
    
    for i, result in enumerate(results[:5], 1):
        improvement = ((baseline_mse - result['val_mse']) / baseline_mse) * 100
        status = "🎉 BETTER!" if improvement > 0 else "📉 Worse"
        
        print(f"   {i}. {result['model_name']:20s} | MSE: {result['val_mse']:6.2f} | {improvement:+5.1f}% | {status}")
        
        improvements.append({
            'model': result['model_name'],
            'mse': result['val_mse'],
            'improvement': improvement
        })
    
    best_improvement = max(improvements, key=lambda x: x['improvement'])
    
    if best_improvement['improvement'] > 0:
        print(f"\n🥇 BREAKTHROUGH! {best_improvement['model']} beats baseline by {best_improvement['improvement']:.1f}%!")
    else:
        print(f"\n😔 No model beats User Segmentation baseline yet...")
        print(f"   Best: {best_improvement['model']} ({best_improvement['improvement']:+.1f}%)")
    
    return improvements

def create_advanced_submission(best_result, X, y, X_test, test_features):
    """En iyi advanced model ile submission"""
    print(f"\n📤 ADVANCED MODEL SUBMISSION")
    print("=" * 45)
    
    model_name = best_result['model_name']
    model = best_result['trained_model']
    
    print(f"✅ Best model: {model_name}")
    print(f"✅ Validation MSE: {best_result['val_mse']:.2f}")
    
    # Full training data ile final model
    model.fit(X, y)
    
    # Test predictions
    y_test_pred = model.predict(X_test)
    y_test_pred = np.clip(y_test_pred, 0, None)
    
    # Submission
    submission = pd.DataFrame({
        'user_session': test_features['user_session'],
        'session_value': y_test_pred
    })
    
    filename = f'advanced_models_{model_name}_submission.csv'
    submission.to_csv(filename, index=False)
    
    print(f"✅ Submission saved: {filename}")
    print(f"📊 Prediction stats:")
    print(f"   Min: {y_test_pred.min():.2f}")
    print(f"   Max: {y_test_pred.max():.2f}")
    print(f"   Mean: {y_test_pred.mean():.2f}")
    print(f"   Std: {y_test_pred.std():.2f}")
    
    return submission, filename

def main():
    """Ana fonksiyon"""
    print("🚀 Week 2 - Adım 9: Advanced Models")
    print("=" * 70)
    
    # Library installation check
    if not install_advanced_models():
        return
    
    # Re-import after potential installation
    global xgb, lgb, cb, XGBOOST_AVAILABLE, LIGHTGBM_AVAILABLE, CATBOOST_AVAILABLE
    
    try:
        import xgboost as xgb
        XGBOOST_AVAILABLE = True
    except ImportError:
        XGBOOST_AVAILABLE = False
    
    try:
        import lightgbm as lgb
        LIGHTGBM_AVAILABLE = True
    except ImportError:
        LIGHTGBM_AVAILABLE = False
    
    try:
        import catboost as cb
        CATBOOST_AVAILABLE = True
    except ImportError:
        CATBOOST_AVAILABLE = False
    
    # En iyi features'ı yükle
    train_features, test_features = load_best_features()
    if train_features is None:
        return
    
    # Veri hazırla
    X, y, X_test, feature_cols = prepare_data_for_advanced_models(train_features, test_features)
    
    # Advanced models oluştur
    models = create_advanced_models()
    
    # Models değerlendir
    results = evaluate_advanced_models(models, X, y, cv=3)
    
    if not results:
        print("❌ Hiçbir model değerlendirilemedi!")
        return
    
    # En iyi model
    best_result = results[0]
    
    # Hyperparameter tuning (sadece advanced models için)
    if any(x in best_result['model_name'] for x in ['xgb', 'lgb', 'cat']):
        tuned_result = hyperparameter_tuning_best_advanced(best_result, X, y)
        
        # Re-evaluate tuned model
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        tuned_result['trained_model'].fit(X_train, y_train)
        y_val_pred = tuned_result['trained_model'].predict(X_val)
        tuned_result['val_mse'] = mean_squared_error(y_val, y_val_pred)
        tuned_result['val_r2'] = r2_score(y_val, y_val_pred)
        
        # Use tuned if better
        if tuned_result['val_mse'] < best_result['val_mse']:
            print(f"🎯 Tuned model is better: {tuned_result['val_mse']:.2f} vs {best_result['val_mse']:.2f}")
            best_result = tuned_result
        else:
            print(f"🔄 Default model is better: {best_result['val_mse']:.2f} vs {tuned_result['val_mse']:.2f}")
    
    # Baseline comparison
    improvements = compare_with_baseline(results)
    
    # Final submission
    submission, filename = create_advanced_submission(best_result, X, y, X_test, test_features)
    
    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv('advanced_models_results.csv', index=False)
    
    print(f"\n✅ Advanced models tamamlandı!")
    print(f"📁 Dosyalar:")
    print(f"   - {filename}")
    print(f"   - advanced_models_results.csv")
    
    print(f"\n🎯 FINAL PERFORMANCE:")
    print(f"   Best Model: {best_result['model_name']}")
    print(f"   Best MSE: {best_result['val_mse']:.2f}")
    print(f"   Best R²: {best_result['val_r2']:.4f}")
    
    baseline_mse = 257.96
    improvement = ((baseline_mse - best_result['val_mse']) / baseline_mse) * 100
    
    if improvement > 0:
        print(f"   🎉 IMPROVEMENT: {improvement:.1f}% better than baseline!")
    else:
        print(f"   📉 Still behind baseline by {abs(improvement):.1f}%")

if __name__ == "__main__":
    main()
