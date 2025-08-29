#!/usr/bin/env python3
"""
Datathon 2025 - Week 2, Adım 8: Ensemble Methods
==============================================

Bu script multiple model combination ile ensemble methods yapar:
- Voting Regressor (hard/soft voting)
- Bagging ensemble
- Different feature sets ile model diversity
- Weighted ensemble
- Cross-validation based ensemble
- Best performing model combination
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import (
    RandomForestRegressor, VotingRegressor, BaggingRegressor,
    GradientBoostingRegressor, ExtraTreesRegressor
)
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, cross_val_score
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

def prepare_data_for_ensemble(train_features, test_features):
    """Ensemble için veri hazırlama"""
    print("\n🔧 VERİ HAZIRLAMA - ENSEMBLE METHODS")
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
    """Base modeller oluştur"""
    print(f"\n🏗️ BASE MODELS OLUŞTURMA")
    print("=" * 50)
    
    # Diverse set of models with default parameters (hyperparameter tuning kötü sonuç verdiği için)
    models = {
        'rf_default': RandomForestRegressor(random_state=42, n_jobs=-1),
        'rf_trees_100': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        'rf_trees_200': RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        'extra_trees': ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        'gradient_boost': GradientBoostingRegressor(random_state=42),
        'ridge_default': Ridge(random_state=42),
        'ridge_alpha1': Ridge(alpha=1.0, random_state=42),
        'ridge_alpha10': Ridge(alpha=10.0, random_state=42),
        'lasso': Lasso(alpha=0.1, random_state=42),
        'elastic_net': ElasticNet(alpha=0.1, random_state=42),
    }
    
    print(f"✅ {len(models)} base model oluşturuldu:")
    for name, model in models.items():
        print(f"   📊 {name}: {type(model).__name__}")
    
    return models

def evaluate_base_models(models, X, y, cv=3):
    """Base modelleri değerlendir"""
    print(f"\n📊 BASE MODELS EVALUATION")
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
            
            print(f"   CV MSE: {cv_mse:.2f} ± {cv_std:.2f}")
            print(f"   Val MSE: {val_mse:.2f} | R²: {val_r2:.4f}")
            
            results.append({
                'model_name': name,
                'model': model,
                'cv_mse': cv_mse,
                'cv_std': cv_std,
                'val_mse': val_mse,
                'val_r2': val_r2,
                'trained_model': model
            })
            
        except Exception as e:
            print(f"   ❌ Error: {e}")
            continue
    
    # Sort by validation MSE
    results = sorted(results, key=lambda x: x['val_mse'])
    
    print(f"\n🏆 BASE MODELS RANKING:")
    for i, result in enumerate(results[:10], 1):
        print(f"   {i}. {result['model_name']}: MSE={result['val_mse']:.2f}")
    
    return results

def create_voting_ensembles(results, X, y):
    """Voting ensemble oluştur"""
    print(f"\n🗳️ VOTING ENSEMBLES")
    print("=" * 40)
    
    # En iyi 5 modeli seç
    top_models = results[:5]
    
    # Model listesi oluştur
    estimators = [(result['model_name'], result['model']) for result in top_models]
    
    print(f"📊 Top 5 models for voting:")
    for name, _ in estimators:
        print(f"   🔹 {name}")
    
    # Voting regressors
    voting_models = {
        'voting_uniform': VotingRegressor(estimators=estimators),
        'voting_inverse_mse': VotingRegressor(estimators=estimators)  # Weights will be set manually
    }
    
    # MSE-based weights (inverse of MSE)
    weights = []
    for result in top_models:
        weight = 1.0 / result['val_mse']
        weights.append(weight)
    
    # Normalize weights
    weights = np.array(weights)
    weights = weights / weights.sum()
    
    print(f"\n📊 MSE-based weights:")
    for i, (result, weight) in enumerate(zip(top_models, weights)):
        print(f"   {result['model_name']}: {weight:.3f}")
    
    # Set weights for weighted voting
    voting_models['voting_weighted'] = VotingRegressor(estimators=estimators)
    
    # Evaluate voting ensembles
    ensemble_results = []
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    for name, voting_model in voting_models.items():
        print(f"\n🔄 {name}:")
        
        try:
            if name == 'voting_weighted':
                # Manual weighted prediction
                voting_model.fit(X_train, y_train)
                
                # Get individual predictions
                individual_preds = []
                for _, estimator in voting_model.named_estimators_.items():
                    pred = estimator.predict(X_val)
                    individual_preds.append(pred)
                
                # Weighted average
                individual_preds = np.array(individual_preds)
                y_val_pred = np.average(individual_preds, axis=0, weights=weights)
                
            else:
                voting_model.fit(X_train, y_train)
                y_val_pred = voting_model.predict(X_val)
            
            val_mse = mean_squared_error(y_val, y_val_pred)
            val_r2 = r2_score(y_val, y_val_pred)
            
            print(f"   Val MSE: {val_mse:.2f} | R²: {val_r2:.4f}")
            
            ensemble_results.append({
                'ensemble_name': name,
                'ensemble_model': voting_model,
                'val_mse': val_mse,
                'val_r2': val_r2,
                'weights': weights if name == 'voting_weighted' else None
            })
            
        except Exception as e:
            print(f"   ❌ Error: {e}")
            continue
    
    return ensemble_results, top_models, weights

def create_bagging_ensembles(X, y):
    """Bagging ensemble oluştur"""
    print(f"\n🎒 BAGGING ENSEMBLES")
    print("=" * 40)
    
    # Different base estimators for bagging
    base_estimators = {
        'bagging_rf': RandomForestRegressor(n_estimators=50, random_state=42),
        'bagging_ridge': Ridge(random_state=42),
        'bagging_extra': ExtraTreesRegressor(n_estimators=50, random_state=42)
    }
    
    bagging_results = []
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    for name, base_estimator in base_estimators.items():
        print(f"\n🔄 {name}:")
        
        try:
            bagging_model = BaggingRegressor(
                base_estimator=base_estimator,
                n_estimators=10,
                random_state=42,
                n_jobs=-1
            )
            
            bagging_model.fit(X_train, y_train)
            y_val_pred = bagging_model.predict(X_val)
            
            val_mse = mean_squared_error(y_val, y_val_pred)
            val_r2 = r2_score(y_val, y_val_pred)
            
            print(f"   Val MSE: {val_mse:.2f} | R²: {val_r2:.4f}")
            
            bagging_results.append({
                'bagging_name': name,
                'bagging_model': bagging_model,
                'val_mse': val_mse,
                'val_r2': val_r2
            })
            
        except Exception as e:
            print(f"   ❌ Error: {e}")
            continue
    
    return bagging_results

def create_custom_weighted_ensemble(results, X, y):
    """Custom weighted ensemble with different strategies"""
    print(f"\n⚖️ CUSTOM WEIGHTED ENSEMBLE")
    print("=" * 45)
    
    # En iyi 7 modeli seç
    top_models = results[:7]
    
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Fit all models
    trained_models = []
    val_predictions = []
    
    for result in top_models:
        model = result['model']
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        
        trained_models.append(model)
        val_predictions.append(pred)
    
    val_predictions = np.array(val_predictions)
    
    # Different weighting strategies
    weighting_strategies = {
        'uniform': np.ones(len(top_models)) / len(top_models),
        'inverse_mse': np.array([1.0 / result['val_mse'] for result in top_models]),
        'inverse_rank': np.array([1.0 / (i + 1) for i in range(len(top_models))]),
        'exponential_decay': np.exp(-np.arange(len(top_models)) * 0.5)
    }
    
    # Normalize weights
    for strategy_name in weighting_strategies:
        weights = weighting_strategies[strategy_name]
        weighting_strategies[strategy_name] = weights / weights.sum()
    
    # Evaluate each strategy
    custom_results = []
    
    for strategy_name, weights in weighting_strategies.items():
        print(f"\n🔄 {strategy_name}_weighted:")
        
        # Weighted average prediction
        y_val_pred = np.average(val_predictions, axis=0, weights=weights)
        
        val_mse = mean_squared_error(y_val, y_val_pred)
        val_r2 = r2_score(y_val, y_val_pred)
        
        print(f"   Val MSE: {val_mse:.2f} | R²: {val_r2:.4f}")
        print(f"   Weights: {[f'{w:.3f}' for w in weights]}")
        
        custom_results.append({
            'strategy_name': strategy_name,
            'weights': weights,
            'val_mse': val_mse,
            'val_r2': val_r2,
            'trained_models': trained_models
        })
    
    return custom_results, top_models

def compare_all_ensembles(results, ensemble_results, bagging_results, custom_results):
    """Tüm ensemble methodları karşılaştır"""
    print(f"\n🏆 ENSEMBLE COMPARISON")
    print("=" * 50)
    
    all_results = []
    
    # Base models
    for result in results[:5]:
        all_results.append({
            'method': 'Base Model',
            'name': result['model_name'],
            'mse': result['val_mse'],
            'r2': result['val_r2'],
            'type': 'base'
        })
    
    # Voting ensembles
    for result in ensemble_results:
        all_results.append({
            'method': 'Voting',
            'name': result['ensemble_name'],
            'mse': result['val_mse'],
            'r2': result['val_r2'],
            'type': 'voting'
        })
    
    # Bagging ensembles
    for result in bagging_results:
        all_results.append({
            'method': 'Bagging',
            'name': result['bagging_name'],
            'mse': result['val_mse'],
            'r2': result['val_r2'],
            'type': 'bagging'
        })
    
    # Custom weighted ensembles
    for result in custom_results:
        all_results.append({
            'method': 'Custom Weighted',
            'name': result['strategy_name'],
            'mse': result['val_mse'],
            'r2': result['val_r2'],
            'type': 'custom'
        })
    
    # Sort by MSE
    all_results = sorted(all_results, key=lambda x: x['mse'])
    
    print(f"\n🥇 OVERALL RANKING:")
    for i, result in enumerate(all_results[:15], 1):
        print(f"   {i:2d}. [{result['method']:15s}] {result['name']:20s} | MSE: {result['mse']:6.2f} | R²: {result['r2']:.4f}")
    
    # Best result
    best_result = all_results[0]
    print(f"\n🎯 BEST ENSEMBLE:")
    print(f"   Method: {best_result['method']}")
    print(f"   Name: {best_result['name']}")
    print(f"   MSE: {best_result['mse']:.2f}")
    print(f"   R²: {best_result['r2']:.4f}")
    
    return all_results, best_result

def create_final_ensemble_submission(best_result, custom_results, X, y, X_test, test_features):
    """En iyi ensemble ile final submission"""
    print(f"\n📤 FINAL ENSEMBLE SUBMISSION")
    print("=" * 45)
    
    # Find the best custom result
    best_custom = None
    for result in custom_results:
        if result['strategy_name'] == best_result['name']:
            best_custom = result
            break
    
    if best_custom is None:
        print("❌ Best custom ensemble bulunamadı!")
        return None
    
    print(f"✅ Strategy: {best_custom['strategy_name']}")
    print(f"✅ Weights: {[f'{w:.3f}' for w in best_custom['weights']]}")
    
    # Train final ensemble on full data
    trained_models = []
    for model in best_custom['trained_models']:
        model.fit(X, y)
        trained_models.append(model)
    
    # Test predictions
    test_predictions = []
    for model in trained_models:
        pred = model.predict(X_test)
        test_predictions.append(pred)
    
    test_predictions = np.array(test_predictions)
    
    # Weighted average
    y_test_pred = np.average(test_predictions, axis=0, weights=best_custom['weights'])
    y_test_pred = np.clip(y_test_pred, 0, None)
    
    # Submission
    submission = pd.DataFrame({
        'user_session': test_features['user_session'],
        'session_value': y_test_pred
    })
    
    submission.to_csv('ensemble_methods_submission.csv', index=False)
    
    print(f"✅ Submission saved: ensemble_methods_submission.csv")
    print(f"📊 Prediction stats:")
    print(f"   Min: {y_test_pred.min():.2f}")
    print(f"   Max: {y_test_pred.max():.2f}")
    print(f"   Mean: {y_test_pred.mean():.2f}")
    print(f"   Std: {y_test_pred.std():.2f}")
    
    return submission

def main():
    """Ana fonksiyon"""
    print("🚀 Week 2 - Adım 8: Ensemble Methods")
    print("=" * 70)
    
    # En iyi features'ı yükle
    train_features, test_features = load_best_features()
    if train_features is None:
        return
    
    # Veri hazırla
    X, y, X_test, feature_cols = prepare_data_for_ensemble(train_features, test_features)
    
    # Base models oluştur
    models = create_base_models()
    
    # Base models değerlendir
    results = evaluate_base_models(models, X, y, cv=3)
    
    # Voting ensembles
    ensemble_results, top_models, weights = create_voting_ensembles(results, X, y)
    
    # Bagging ensembles
    bagging_results = create_bagging_ensembles(X, y)
    
    # Custom weighted ensembles
    custom_results, top_models_custom = create_custom_weighted_ensemble(results, X, y)
    
    # Compare all
    all_results, best_result = compare_all_ensembles(results, ensemble_results, bagging_results, custom_results)
    
    # Final submission
    if best_result['type'] == 'custom':
        submission = create_final_ensemble_submission(
            best_result, custom_results, X, y, X_test, test_features
        )
    
    # Save results
    results_df = pd.DataFrame(all_results)
    results_df.to_csv('ensemble_methods_results.csv', index=False)
    
    print(f"\n✅ Ensemble methods tamamlandı!")
    print(f"📁 Dosyalar:")
    print(f"   - ensemble_methods_submission.csv")
    print(f"   - ensemble_methods_results.csv")
    
    print(f"\n🎯 PERFORMANCE SUMMARY:")
    print(f"   Best Ensemble: {best_result['method']} - {best_result['name']}")
    print(f"   Best MSE: {best_result['mse']:.2f}")
    print(f"   Best R²: {best_result['r2']:.4f}")
    
    # User Segmentation ile karşılaştır
    baseline_mse = 257.96
    improvement = ((baseline_mse - best_result['mse']) / baseline_mse) * 100
    
    print(f"\n📊 Baseline Comparison:")
    print(f"   User Segmentation MSE: {baseline_mse:.2f}")
    print(f"   Ensemble MSE: {best_result['mse']:.2f}")
    
    if improvement > 0:
        print(f"   Improvement: {improvement:.1f}% better! 🎉")
    else:
        print(f"   Change: {abs(improvement):.1f}% worse 📉")

if __name__ == "__main__":
    main()
