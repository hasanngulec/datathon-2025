#!/usr/bin/env python3
"""
Datathon 2025 - Week 2, Adım 10: Model Stacking
==============================================

Bu script model stacking ile meta-learning yapar:
- Base models: RF, ExtraTrees, XGBoost, LightGBM, Ridge
- Meta-model: Linear Regression, Ridge, Lasso, RF
- Cross-validation based stacking
- Multi-level stacking (Level-1, Level-2)
- User Segmentation features ile (best: 257.96 MSE)
- Out-of-fold predictions
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge, Lasso, LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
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

def prepare_data_for_stacking(train_features, test_features):
    """Stacking için veri hazırlama"""
    print("\n🔧 VERİ HAZIRLAMA - MODEL STACKING")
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

def create_base_models():
    """Stacking için base modeller oluştur"""
    print(f"\n🏗️ BASE MODELS OLUŞTURMA - STACKING")
    print("=" * 60)
    
    base_models = {
        # Tree-based (diverse approaches)
        'rf_default': RandomForestRegressor(random_state=42, n_jobs=-1),
        'rf_conservative': RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1),
        'extra_default': ExtraTreesRegressor(random_state=42, n_jobs=-1),
        'extra_conservative': ExtraTreesRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1),
        
        # Linear models
        'ridge_alpha1': Ridge(alpha=1.0, random_state=42),
        'ridge_alpha10': Ridge(alpha=10.0, random_state=42),
        'lasso_alpha01': Lasso(alpha=0.1, random_state=42, max_iter=2000),
    }
    
    # Advanced models if available
    if XGBOOST_AVAILABLE:
        base_models.update({
            'xgb_conservative': xgb.XGBRegressor(
                n_estimators=100, max_depth=6, learning_rate=0.1,
                subsample=0.8, colsample_bytree=0.8,
                random_state=42, n_jobs=-1, verbosity=0
            ),
            'xgb_aggressive': xgb.XGBRegressor(
                n_estimators=150, max_depth=8, learning_rate=0.05,
                subsample=0.9, colsample_bytree=0.9,
                random_state=42, n_jobs=-1, verbosity=0
            )
        })
        print("✅ XGBoost models added")
    
    if LIGHTGBM_AVAILABLE:
        base_models.update({
            'lgb_default': lgb.LGBMRegressor(
                n_estimators=100, max_depth=6, learning_rate=0.1,
                subsample=0.8, colsample_bytree=0.8,
                random_state=42, n_jobs=-1, verbosity=-1
            )
        })
        print("✅ LightGBM model added")
    
    print(f"\n📊 Total base models: {len(base_models)}")
    for name, model in base_models.items():
        print(f"   🔸 {name}: {type(model).__name__}")
    
    return base_models

def create_meta_models():
    """Meta-modeller oluştur"""
    print(f"\n🎯 META-MODELS OLUŞTURMA")
    print("=" * 40)
    
    meta_models = {
        'linear_reg': LinearRegression(),
        'ridge_meta': Ridge(alpha=1.0, random_state=42),
        'ridge_meta_strong': Ridge(alpha=10.0, random_state=42),
        'lasso_meta': Lasso(alpha=0.1, random_state=42, max_iter=2000),
        'rf_meta': RandomForestRegressor(n_estimators=50, max_depth=5, random_state=42, n_jobs=-1)
    }
    
    print(f"📊 Meta models: {len(meta_models)}")
    for name, model in meta_models.items():
        print(f"   🎯 {name}: {type(model).__name__}")
    
    return meta_models

def generate_oof_predictions(base_models, X, y, cv_folds=5):
    """Out-of-fold predictions oluştur"""
    print(f"\n🔄 OUT-OF-FOLD PREDICTIONS")
    print("=" * 50)
    
    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
    
    # OOF predictions storage
    oof_predictions = pd.DataFrame(index=X.index)
    model_scores = {}
    
    for name, model in base_models.items():
        print(f"\n🔄 {name}:")
        
        try:
            # Out-of-fold predictions
            oof_pred = cross_val_predict(model, X, y, cv=kf, n_jobs=-1)
            oof_predictions[name] = oof_pred
            
            # Calculate OOF score
            oof_mse = mean_squared_error(y, oof_pred)
            oof_r2 = r2_score(y, oof_pred)
            
            print(f"   OOF MSE: {oof_mse:.2f} | R²: {oof_r2:.4f}")
            
            model_scores[name] = {
                'oof_mse': oof_mse,
                'oof_r2': oof_r2,
                'model': model
            }
            
        except Exception as e:
            print(f"   ❌ Error: {e}")
            continue
    
    print(f"\n✅ OOF predictions shape: {oof_predictions.shape}")
    print(f"✅ Successful models: {len(model_scores)}")
    
    return oof_predictions, model_scores

def train_meta_models(meta_models, oof_predictions, y):
    """Meta-modelleri train et"""
    print(f"\n🎯 META-MODELS TRAINING")
    print("=" * 45)
    
    # Train/validation split for meta-model evaluation
    X_meta_train, X_meta_val, y_meta_train, y_meta_val = train_test_split(
        oof_predictions, y, test_size=0.2, random_state=42
    )
    
    meta_results = {}
    
    for name, meta_model in meta_models.items():
        print(f"\n🔄 {name}:")
        
        try:
            # Train meta-model
            meta_model.fit(X_meta_train, y_meta_train)
            
            # Predictions
            y_meta_pred = meta_model.predict(X_meta_val)
            
            # Scores
            meta_mse = mean_squared_error(y_meta_val, y_meta_pred)
            meta_r2 = r2_score(y_meta_val, y_meta_pred)
            
            print(f"   Meta MSE: {meta_mse:.2f} | R²: {meta_r2:.4f}")
            
            meta_results[name] = {
                'meta_mse': meta_mse,
                'meta_r2': meta_r2,
                'trained_model': meta_model
            }
            
        except Exception as e:
            print(f"   ❌ Error: {e}")
            continue
    
    # Sort by MSE
    sorted_meta = sorted(meta_results.items(), key=lambda x: x[1]['meta_mse'])
    
    print(f"\n🏆 META-MODELS RANKING:")
    for i, (name, result) in enumerate(sorted_meta, 1):
        print(f"   {i}. {name:20s} | MSE: {result['meta_mse']:6.2f} | R²: {result['meta_r2']:.4f}")
    
    best_meta_name, best_meta_result = sorted_meta[0]
    
    return meta_results, best_meta_name, best_meta_result

def generate_test_predictions(base_models, meta_model, X, y, X_test):
    """Test predictions oluştur"""
    print(f"\n📊 TEST PREDICTIONS GENERATION")
    print("=" * 50)
    
    # Train all base models on full training data
    base_test_predictions = pd.DataFrame(index=X_test.index)
    
    print("🔄 Training base models on full data...")
    for name, model in base_models.items():
        try:
            model.fit(X, y)
            test_pred = model.predict(X_test)
            base_test_predictions[name] = test_pred
            print(f"   ✅ {name}: predictions generated")
        except Exception as e:
            print(f"   ❌ {name}: {e}")
            continue
    
    # Generate meta predictions
    print(f"\n🎯 Meta-model predictions...")
    meta_test_pred = meta_model.predict(base_test_predictions)
    
    print(f"✅ Base predictions shape: {base_test_predictions.shape}")
    print(f"✅ Meta predictions generated: {len(meta_test_pred):,}")
    
    return base_test_predictions, meta_test_pred

def evaluate_stacking_performance(meta_results, oof_predictions, y):
    """Stacking performance'ı değerlendir"""
    print(f"\n📊 STACKING PERFORMANCE EVALUATION")
    print("=" * 55)
    
    baseline_mse = 257.96  # User Segmentation best result
    
    print(f"🎯 Target: Beat User Segmentation MSE = {baseline_mse:.2f}")
    print(f"\n📈 Stacking Performance:")
    
    improvements = []
    
    for name, result in meta_results.items():
        improvement = ((baseline_mse - result['meta_mse']) / baseline_mse) * 100
        status = "🎉 BETTER!" if improvement > 0 else "📉 Worse"
        
        print(f"   {name:20s} | MSE: {result['meta_mse']:6.2f} | {improvement:+5.1f}% | {status}")
        
        improvements.append({
            'meta_model': name,
            'mse': result['meta_mse'],
            'improvement': improvement
        })
    
    # Best stacking result
    best_improvement = max(improvements, key=lambda x: x['improvement'])
    
    print(f"\n📊 BASE MODELS INDIVIDUAL PERFORMANCE:")
    # OOF predictions as ensemble (simple average)
    simple_ensemble_pred = oof_predictions.mean(axis=1)
    ensemble_mse = mean_squared_error(y, simple_ensemble_pred)
    ensemble_improvement = ((baseline_mse - ensemble_mse) / baseline_mse) * 100
    ensemble_status = "🎉 BETTER!" if ensemble_improvement > 0 else "📉 Worse"
    
    print(f"   Simple Average Ensemble | MSE: {ensemble_mse:6.2f} | {ensemble_improvement:+5.1f}% | {ensemble_status}")
    
    # Best individual base model
    best_base_model = None
    best_base_mse = float('inf')
    for col in oof_predictions.columns:
        base_mse = mean_squared_error(y, oof_predictions[col])
        if base_mse < best_base_mse:
            best_base_mse = base_mse
            best_base_model = col
    
    base_improvement = ((baseline_mse - best_base_mse) / baseline_mse) * 100
    base_status = "🎉 BETTER!" if base_improvement > 0 else "📉 Worse"
    print(f"   Best Base ({best_base_model}) | MSE: {best_base_mse:6.2f} | {base_improvement:+5.1f}% | {base_status}")
    
    print(f"\n🎯 STACKING CONCLUSIONS:")
    if best_improvement['improvement'] > 0:
        print(f"   🥇 BREAKTHROUGH! {best_improvement['meta_model']} beats baseline by {best_improvement['improvement']:.1f}%!")
    else:
        print(f"   😔 No stacking model beats User Segmentation baseline...")
        print(f"   Best: {best_improvement['meta_model']} ({best_improvement['improvement']:+.1f}%)")
    
    # Compare stacking vs simple ensemble
    if best_improvement['improvement'] > ensemble_improvement:
        print(f"   🎯 Meta-learning beats simple ensemble by {(best_improvement['improvement'] - ensemble_improvement):.1f}%")
    else:
        print(f"   🤔 Simple ensemble beats meta-learning by {(ensemble_improvement - best_improvement['improvement']):.1f}%")
    
    return improvements, ensemble_mse, best_base_mse

def create_stacking_submission(meta_test_pred, test_features, best_meta_name):
    """Stacking submission oluştur"""
    print(f"\n📤 STACKING SUBMISSION")
    print("=" * 35)
    
    print(f"✅ Best meta-model: {best_meta_name}")
    
    # Clip negative predictions
    meta_test_pred = np.clip(meta_test_pred, 0, None)
    
    # Submission
    submission = pd.DataFrame({
        'user_session': test_features['user_session'],
        'session_value': meta_test_pred
    })
    
    filename = f'model_stacking_{best_meta_name}_submission.csv'
    submission.to_csv(filename, index=False)
    
    print(f"✅ Submission saved: {filename}")
    print(f"📊 Prediction stats:")
    print(f"   Min: {meta_test_pred.min():.2f}")
    print(f"   Max: {meta_test_pred.max():.2f}")
    print(f"   Mean: {meta_test_pred.mean():.2f}")
    print(f"   Std: {meta_test_pred.std():.2f}")
    
    return submission, filename

def analyze_base_model_contributions(oof_predictions, best_meta_model):
    """Base model contributions analizi"""
    print(f"\n🔍 BASE MODEL CONTRIBUTIONS ANALYSIS")
    print("=" * 55)
    
    # Meta-model coefficients (if linear)
    if hasattr(best_meta_model, 'coef_'):
        print(f"📊 Meta-model coefficients (feature importance):")
        coeffs = best_meta_model.coef_
        
        # Sort by absolute coefficient value
        coeff_importance = []
        for i, col in enumerate(oof_predictions.columns):
            coeff_importance.append((col, abs(coeffs[i]), coeffs[i]))
        
        coeff_importance.sort(key=lambda x: x[1], reverse=True)
        
        for i, (model_name, abs_coeff, coeff) in enumerate(coeff_importance, 1):
            direction = "📈" if coeff > 0 else "📉"
            print(f"   {i:2d}. {model_name:20s} | Coeff: {coeff:+7.3f} | {direction}")
        
        # Intercept
        if hasattr(best_meta_model, 'intercept_'):
            print(f"\n   Intercept: {best_meta_model.intercept_:.3f}")
    
    elif hasattr(best_meta_model, 'feature_importances_'):
        print(f"📊 Meta-model feature importances:")
        importances = best_meta_model.feature_importances_
        
        # Sort by importance
        feat_importance = []
        for i, col in enumerate(oof_predictions.columns):
            feat_importance.append((col, importances[i]))
        
        feat_importance.sort(key=lambda x: x[1], reverse=True)
        
        for i, (model_name, importance) in enumerate(feat_importance, 1):
            print(f"   {i:2d}. {model_name:20s} | Importance: {importance:.4f}")
    
    else:
        print(f"❌ Meta-model coefficients/importances not available")
    
    # Correlation analysis
    print(f"\n📊 Base model correlations:")
    corr_matrix = oof_predictions.corr()
    
    # Find highest and lowest correlations
    corr_pairs = []
    models = list(oof_predictions.columns)
    for i in range(len(models)):
        for j in range(i+1, len(models)):
            corr_val = corr_matrix.loc[models[i], models[j]]
            corr_pairs.append((models[i], models[j], corr_val))
    
    # Sort by correlation
    corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)
    
    print(f"   Top 5 correlations:")
    for i, (model1, model2, corr) in enumerate(corr_pairs[:5], 1):
        diversity = "🔄" if abs(corr) < 0.8 else "🔗"
        print(f"   {i}. {model1} ↔ {model2}: {corr:.3f} {diversity}")

def main():
    """Ana fonksiyon"""
    print("🚀 Week 2 - Adım 10: Model Stacking")
    print("=" * 70)
    
    # En iyi features'ı yükle
    train_features, test_features = load_best_features()
    if train_features is None:
        return
    
    # Veri hazırla
    X, y, X_test, feature_cols = prepare_data_for_stacking(train_features, test_features)
    
    # Base models oluştur
    base_models = create_base_models()
    
    # Meta models oluştur
    meta_models = create_meta_models()
    
    # Out-of-fold predictions
    oof_predictions, model_scores = generate_oof_predictions(base_models, X, y, cv_folds=5)
    
    if oof_predictions.empty:
        print("❌ OOF predictions oluşturulamadı!")
        return
    
    # Train meta-models
    meta_results, best_meta_name, best_meta_result = train_meta_models(meta_models, oof_predictions, y)
    
    # Performance evaluation
    improvements, ensemble_mse, best_base_mse = evaluate_stacking_performance(meta_results, oof_predictions, y)
    
    # Generate test predictions
    base_test_predictions, meta_test_pred = generate_test_predictions(
        base_models, best_meta_result['trained_model'], X, y, X_test
    )
    
    # Create submission
    submission, filename = create_stacking_submission(meta_test_pred, test_features, best_meta_name)
    
    # Analyze contributions
    analyze_base_model_contributions(oof_predictions, best_meta_result['trained_model'])
    
    # Save results
    results_df = pd.DataFrame(improvements)
    results_df.to_csv('model_stacking_results.csv', index=False)
    
    # Save OOF predictions for analysis
    oof_predictions.to_csv('oof_predictions.csv', index=True)
    
    print(f"\n✅ Model stacking tamamlandı!")
    print(f"📁 Dosyalar:")
    print(f"   - {filename}")
    print(f"   - model_stacking_results.csv")
    print(f"   - oof_predictions.csv")
    
    print(f"\n🎯 FINAL STACKING PERFORMANCE:")
    best_improvement = max(improvements, key=lambda x: x['improvement'])
    print(f"   Best Meta-Model: {best_improvement['meta_model']}")
    print(f"   Best MSE: {best_improvement['mse']:.2f}")
    
    baseline_mse = 257.96
    if best_improvement['improvement'] > 0:
        print(f"   🎉 IMPROVEMENT: {best_improvement['improvement']:.1f}% better than baseline!")
    else:
        print(f"   📉 Still behind baseline by {abs(best_improvement['improvement']):.1f}%")
    
    print(f"\n📊 Method Comparison:")
    print(f"   User Segmentation: {baseline_mse:.2f} MSE")
    print(f"   Best Stacking: {best_improvement['mse']:.2f} MSE")
    print(f"   Simple Ensemble: {ensemble_mse:.2f} MSE")
    print(f"   Best Base Model: {best_base_mse:.2f} MSE")

if __name__ == "__main__":
    main()
