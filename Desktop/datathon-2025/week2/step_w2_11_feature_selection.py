#!/usr/bin/env python3
"""
Datathon 2025 - Week 2, Adım 11: Feature Selection
==============================================

Bu script comprehensive feature selection yapar:
- Recursive Feature Elimination (RFE)
- Feature importance-based selection
- Correlation-based feature removal
- Univariate feature selection (f_regression)
- Stability selection
- User Segmentation features ile başlangıç (best: 257.96 MSE)
- Multiple algorithms ile feature selection comparison
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.feature_selection import (
    RFE, SelectKBest, SelectPercentile, f_regression,
    mutual_info_regression, VarianceThreshold
)
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Advanced models
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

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

def prepare_data_for_feature_selection(train_features, test_features):
    """Feature selection için veri hazırlama"""
    print("\n🔧 VERİ HAZIRLAMA - FEATURE SELECTION")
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
    
    print(f"📊 Total features: {len(feature_cols)}")
    print(f"📏 Train samples: {len(X):,}")
    print(f"📏 Test samples: {len(X_test):,}")
    
    # Feature statistics
    print(f"\n📊 Feature Statistics:")
    print(f"   Numeric features: {len(feature_cols)}")
    print(f"   Zero variance features: {(X.var() == 0).sum()}")
    print(f"   High correlation pairs: {count_high_correlations(X)}")
    
    return X, y, X_test, feature_cols

def count_high_correlations(X, threshold=0.95):
    """Yüksek korelasyonlu feature çiftlerini say"""
    corr_matrix = X.corr().abs()
    upper_triangle = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    high_corr_pairs = (upper_triangle > threshold).sum().sum()
    return high_corr_pairs

def remove_low_variance_features(X, X_test, threshold=0.01):
    """Düşük variance'lı feature'ları kaldır"""
    print(f"\n🔍 LOW VARIANCE FEATURE REMOVAL")
    print("=" * 50)
    
    # Variance threshold
    selector = VarianceThreshold(threshold=threshold)
    X_reduced = selector.fit_transform(X)
    X_test_reduced = selector.transform(X_test)
    
    # Get selected feature names
    selected_features = X.columns[selector.get_support()].tolist()
    removed_features = X.columns[~selector.get_support()].tolist()
    
    print(f"📊 Variance threshold: {threshold}")
    print(f"✅ Kept features: {len(selected_features)}")
    print(f"❌ Removed features: {len(removed_features)}")
    
    if removed_features:
        print(f"🗑️ Removed: {removed_features}")
    
    X_variance_filtered = pd.DataFrame(X_reduced, columns=selected_features, index=X.index)
    X_test_variance_filtered = pd.DataFrame(X_test_reduced, columns=selected_features, index=X_test.index)
    
    return X_variance_filtered, X_test_variance_filtered, selected_features

def remove_high_correlation_features(X, X_test, threshold=0.95):
    """Yüksek korelasyonlu feature'ları kaldır"""
    print(f"\n🔍 HIGH CORRELATION FEATURE REMOVAL")
    print("=" * 55)
    
    # Correlation matrix
    corr_matrix = X.corr().abs()
    
    # Find high correlation pairs
    upper_triangle = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    
    # Features to remove
    to_remove = set()
    high_corr_pairs = []
    
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            if upper_triangle.iloc[i, j] > threshold:
                feature1 = corr_matrix.columns[i]
                feature2 = corr_matrix.columns[j]
                correlation = upper_triangle.iloc[i, j]
                
                high_corr_pairs.append((feature1, feature2, correlation))
                
                # Remove the feature with lower variance
                if X[feature1].var() < X[feature2].var():
                    to_remove.add(feature1)
                else:
                    to_remove.add(feature2)
    
    # Remove features
    features_to_keep = [col for col in X.columns if col not in to_remove]
    
    print(f"📊 Correlation threshold: {threshold}")
    print(f"🔗 High correlation pairs found: {len(high_corr_pairs)}")
    print(f"❌ Features to remove: {len(to_remove)}")
    print(f"✅ Features to keep: {len(features_to_keep)}")
    
    if high_corr_pairs:
        print(f"\n🔗 High correlation pairs:")
        for i, (f1, f2, corr) in enumerate(high_corr_pairs[:10], 1):  # Show top 10
            removed = f1 if f1 in to_remove else f2
            print(f"   {i:2d}. {f1} ↔ {f2}: {corr:.3f} (removed: {removed})")
        
        if len(high_corr_pairs) > 10:
            print(f"   ... and {len(high_corr_pairs) - 10} more pairs")
    
    X_corr_filtered = X[features_to_keep]
    X_test_corr_filtered = X_test[features_to_keep]
    
    return X_corr_filtered, X_test_corr_filtered, features_to_keep

def univariate_feature_selection(X, y, X_test, method='f_regression', k=20):
    """Univariate feature selection"""
    print(f"\n🔍 UNIVARIATE FEATURE SELECTION")
    print("=" * 50)
    
    if method == 'f_regression':
        selector = SelectKBest(score_func=f_regression, k=k)
    elif method == 'mutual_info':
        selector = SelectKBest(score_func=mutual_info_regression, k=k)
    else:
        raise ValueError("Method must be 'f_regression' or 'mutual_info'")
    
    X_selected = selector.fit_transform(X, y)
    X_test_selected = selector.transform(X_test)
    
    # Get selected features and scores
    selected_features = X.columns[selector.get_support()].tolist()
    feature_scores = selector.scores_[selector.get_support()]
    
    print(f"📊 Method: {method}")
    print(f"📊 K (features to select): {k}")
    print(f"✅ Selected features: {len(selected_features)}")
    
    # Show top features
    feature_score_pairs = list(zip(selected_features, feature_scores))
    feature_score_pairs.sort(key=lambda x: x[1], reverse=True)
    
    print(f"\n🏆 Top 10 selected features:")
    for i, (feature, score) in enumerate(feature_score_pairs[:10], 1):
        print(f"   {i:2d}. {feature:30s} | Score: {score:8.2f}")
    
    X_univariate = pd.DataFrame(X_selected, columns=selected_features, index=X.index)
    X_test_univariate = pd.DataFrame(X_test_selected, columns=selected_features, index=X_test.index)
    
    return X_univariate, X_test_univariate, selected_features, feature_score_pairs

def recursive_feature_elimination(X, y, X_test, model_type='rf', n_features=20):
    """Recursive Feature Elimination"""
    print(f"\n🔍 RECURSIVE FEATURE ELIMINATION")
    print("=" * 50)
    
    # Model seçimi
    if model_type == 'rf':
        estimator = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
    elif model_type == 'ridge':
        estimator = Ridge(alpha=1.0, random_state=42)
    elif model_type == 'xgb' and XGBOOST_AVAILABLE:
        estimator = xgb.XGBRegressor(n_estimators=50, random_state=42, verbosity=0)
    else:
        estimator = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
        model_type = 'rf'
    
    # RFE
    rfe = RFE(estimator=estimator, n_features_to_select=n_features, step=5)
    X_rfe = rfe.fit_transform(X, y)
    X_test_rfe = rfe.transform(X_test)
    
    # Selected features
    selected_features = X.columns[rfe.support_].tolist()
    feature_rankings = rfe.ranking_[rfe.support_]
    
    print(f"📊 Model: {model_type}")
    print(f"📊 Target features: {n_features}")
    print(f"✅ Selected features: {len(selected_features)}")
    
    # Show selected features with rankings
    feature_rank_pairs = list(zip(selected_features, feature_rankings))
    feature_rank_pairs.sort(key=lambda x: x[1])
    
    print(f"\n🏆 Selected features (by ranking):")
    for i, (feature, rank) in enumerate(feature_rank_pairs[:15], 1):
        print(f"   {i:2d}. {feature:30s} | Rank: {rank}")
    
    X_rfe_df = pd.DataFrame(X_rfe, columns=selected_features, index=X.index)
    X_test_rfe_df = pd.DataFrame(X_test_rfe, columns=selected_features, index=X_test.index)
    
    return X_rfe_df, X_test_rfe_df, selected_features

def importance_based_selection(X, y, X_test, model_type='rf', top_k=25):
    """Feature importance-based selection"""
    print(f"\n🔍 IMPORTANCE-BASED FEATURE SELECTION")
    print("=" * 60)
    
    # Model seçimi
    if model_type == 'rf':
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    elif model_type == 'extra':
        model = ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    elif model_type == 'xgb' and XGBOOST_AVAILABLE:
        model = xgb.XGBRegressor(n_estimators=100, random_state=42, verbosity=0)
    else:
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        model_type = 'rf'
    
    # Fit model
    model.fit(X, y)
    
    # Get feature importances
    importances = model.feature_importances_
    feature_importance_pairs = list(zip(X.columns, importances))
    feature_importance_pairs.sort(key=lambda x: x[1], reverse=True)
    
    # Select top K features
    selected_features = [pair[0] for pair in feature_importance_pairs[:top_k]]
    
    print(f"📊 Model: {model_type}")
    print(f"📊 Top K: {top_k}")
    print(f"✅ Selected features: {len(selected_features)}")
    
    print(f"\n🏆 Top {min(15, top_k)} features by importance:")
    for i, (feature, importance) in enumerate(feature_importance_pairs[:15], 1):
        selected = "✅" if feature in selected_features else "❌"
        print(f"   {i:2d}. {feature:30s} | Importance: {importance:.4f} {selected}")
    
    X_importance = X[selected_features]
    X_test_importance = X_test[selected_features]
    
    return X_importance, X_test_importance, selected_features, feature_importance_pairs

def evaluate_feature_selection_methods(methods_results, original_X, y):
    """Feature selection methodlarını değerlendir"""
    print(f"\n📊 FEATURE SELECTION METHODS EVALUATION")
    print("=" * 60)
    
    baseline_mse = 257.96  # User Segmentation best result
    results = []
    
    # Original baseline
    X_train, X_val, y_train, y_val = train_test_split(original_X, y, test_size=0.2, random_state=42)
    
    # Evaluate original features
    rf_original = RandomForestRegressor(random_state=42, n_jobs=-1)
    rf_original.fit(X_train, y_train)
    y_val_pred_original = rf_original.predict(X_val)
    original_mse = mean_squared_error(y_val, y_val_pred_original)
    original_r2 = r2_score(y_val, y_val_pred_original)
    
    print(f"📊 Original features ({original_X.shape[1]} features):")
    print(f"   MSE: {original_mse:.2f} | R²: {original_r2:.4f}")
    
    results.append({
        'method': 'Original',
        'n_features': original_X.shape[1],
        'mse': original_mse,
        'r2': original_r2,
        'vs_baseline': ((baseline_mse - original_mse) / baseline_mse) * 100
    })
    
    # Evaluate each method
    for method_name, (X_selected, _, selected_features) in methods_results.items():
        print(f"\n📊 {method_name} ({len(selected_features)} features):")
        
        try:
            # Prepare data
            X_sel_train = X_selected.loc[X_train.index]
            X_sel_val = X_selected.loc[X_val.index]
            
            # Train model
            rf_method = RandomForestRegressor(random_state=42, n_jobs=-1)
            rf_method.fit(X_sel_train, y_train)
            
            # Predict
            y_val_pred_method = rf_method.predict(X_sel_val)
            method_mse = mean_squared_error(y_val, y_val_pred_method)
            method_r2 = r2_score(y_val, y_val_pred_method)
            
            # Calculate improvements
            vs_original = ((original_mse - method_mse) / original_mse) * 100
            vs_baseline = ((baseline_mse - method_mse) / baseline_mse) * 100
            
            print(f"   MSE: {method_mse:.2f} | R²: {method_r2:.4f}")
            print(f"   vs Original: {vs_original:+.1f}% | vs Baseline: {vs_baseline:+.1f}%")
            
            results.append({
                'method': method_name,
                'n_features': len(selected_features),
                'mse': method_mse,
                'r2': method_r2,
                'vs_original': vs_original,
                'vs_baseline': vs_baseline
            })
            
        except Exception as e:
            print(f"   ❌ Error: {e}")
            continue
    
    # Sort by MSE
    results = sorted(results, key=lambda x: x['mse'])
    
    print(f"\n🏆 FEATURE SELECTION RANKING:")
    for i, result in enumerate(results, 1):
        improvement = result.get('vs_baseline', 0)
        status = "🎉" if improvement > 0 else "📉"
        print(f"   {i}. {result['method']:25s} | {result['n_features']:2d} features | MSE: {result['mse']:6.2f} | {improvement:+5.1f}% {status}")
    
    return results

def create_feature_selection_submission(best_result, methods_results, original_X, y, X_test, test_features):
    """En iyi feature selection ile submission"""
    print(f"\n📤 FEATURE SELECTION SUBMISSION")
    print("=" * 50)
    
    best_method = best_result['method']
    
    if best_method == 'Original':
        X_final = original_X
        X_test_final = X_test
        print(f"✅ Using original features ({original_X.shape[1]} features)")
    else:
        X_final, X_test_final, selected_features = methods_results[best_method]
        print(f"✅ Using {best_method} ({len(selected_features)} features)")
    
    # Train final model
    final_model = RandomForestRegressor(random_state=42, n_jobs=-1)
    final_model.fit(X_final, y)
    
    # Test predictions
    y_test_pred = final_model.predict(X_test_final)
    y_test_pred = np.clip(y_test_pred, 0, None)
    
    # Submission
    submission = pd.DataFrame({
        'user_session': test_features['user_session'],
        'session_value': y_test_pred
    })
    
    filename = f'feature_selection_{best_method.lower()}_submission.csv'
    submission.to_csv(filename, index=False)
    
    print(f"✅ Submission saved: {filename}")
    print(f"📊 Final model: RandomForestRegressor")
    print(f"📊 Features used: {X_final.shape[1]}")
    print(f"📊 Validation MSE: {best_result['mse']:.2f}")
    print(f"📊 Prediction stats:")
    print(f"   Min: {y_test_pred.min():.2f}")
    print(f"   Max: {y_test_pred.max():.2f}")
    print(f"   Mean: {y_test_pred.mean():.2f}")
    print(f"   Std: {y_test_pred.std():.2f}")
    
    return submission, filename

def analyze_feature_overlap(methods_results):
    """Feature selection methodları arasındaki overlap analizi"""
    print(f"\n🔍 FEATURE OVERLAP ANALYSIS")
    print("=" * 50)
    
    # Get all selected feature sets
    feature_sets = {}
    for method_name, (_, _, selected_features) in methods_results.items():
        feature_sets[method_name] = set(selected_features)
    
    methods = list(feature_sets.keys())
    
    print(f"📊 Feature set sizes:")
    for method, features in feature_sets.items():
        print(f"   {method:25s}: {len(features):2d} features")
    
    # Pairwise overlaps
    print(f"\n🔗 Pairwise overlaps:")
    for i in range(len(methods)):
        for j in range(i+1, len(methods)):
            method1, method2 = methods[i], methods[j]
            set1, set2 = feature_sets[method1], feature_sets[method2]
            
            intersection = set1.intersection(set2)
            union = set1.union(set2)
            
            overlap_ratio = len(intersection) / len(union) if len(union) > 0 else 0
            
            print(f"   {method1} ∩ {method2}: {len(intersection):2d} features ({overlap_ratio:.2f} Jaccard)")
    
    # Most commonly selected features
    all_features = set()
    for features in feature_sets.values():
        all_features.update(features)
    
    feature_counts = {}
    for feature in all_features:
        count = sum(1 for features in feature_sets.values() if feature in features)
        feature_counts[feature] = count
    
    # Sort by frequency
    common_features = sorted(feature_counts.items(), key=lambda x: x[1], reverse=True)
    
    print(f"\n🏆 Most commonly selected features:")
    for i, (feature, count) in enumerate(common_features[:15], 1):
        print(f"   {i:2d}. {feature:30s} | Selected by {count}/{len(methods)} methods")

def main():
    """Ana fonksiyon"""
    print("🚀 Week 2 - Adım 11: Feature Selection")
    print("=" * 70)
    
    # En iyi features'ı yükle
    train_features, test_features = load_best_features()
    if train_features is None:
        return
    
    # Veri hazırla
    X, y, X_test, feature_cols = prepare_data_for_feature_selection(train_features, test_features)
    
    # Store original data
    original_X = X.copy()
    original_X_test = X_test.copy()
    
    # 1. Low variance removal
    X_variance, X_test_variance, variance_features = remove_low_variance_features(X, X_test, threshold=0.01)
    
    # 2. High correlation removal
    X_corr, X_test_corr, corr_features = remove_high_correlation_features(X_variance, X_test_variance, threshold=0.95)
    
    # 3. Univariate selection (f_regression)
    X_univariate_f, X_test_univariate_f, univariate_f_features, _ = univariate_feature_selection(
        X_corr, y, X_test_corr, method='f_regression', k=20
    )
    
    # 4. Univariate selection (mutual_info)
    X_univariate_mi, X_test_univariate_mi, univariate_mi_features, _ = univariate_feature_selection(
        X_corr, y, X_test_corr, method='mutual_info', k=20
    )
    
    # 5. RFE with RandomForest
    X_rfe_rf, X_test_rfe_rf, rfe_rf_features = recursive_feature_elimination(
        X_corr, y, X_test_corr, model_type='rf', n_features=20
    )
    
    # 6. RFE with Ridge
    X_rfe_ridge, X_test_rfe_ridge, rfe_ridge_features = recursive_feature_elimination(
        X_corr, y, X_test_corr, model_type='ridge', n_features=20
    )
    
    # 7. Importance-based (RandomForest)
    X_imp_rf, X_test_imp_rf, imp_rf_features, _ = importance_based_selection(
        X_corr, y, X_test_corr, model_type='rf', top_k=25
    )
    
    # 8. Importance-based (ExtraTrees)
    X_imp_extra, X_test_imp_extra, imp_extra_features, _ = importance_based_selection(
        X_corr, y, X_test_corr, model_type='extra', top_k=25
    )
    
    # Collect all methods
    methods_results = {
        'Variance+Correlation': (X_corr, X_test_corr, corr_features),
        'Univariate_F': (X_univariate_f, X_test_univariate_f, univariate_f_features),
        'Univariate_MI': (X_univariate_mi, X_test_univariate_mi, univariate_mi_features),
        'RFE_RandomForest': (X_rfe_rf, X_test_rfe_rf, rfe_rf_features),
        'RFE_Ridge': (X_rfe_ridge, X_test_rfe_ridge, rfe_ridge_features),
        'Importance_RF': (X_imp_rf, X_test_imp_rf, imp_rf_features),
        'Importance_Extra': (X_imp_extra, X_test_imp_extra, imp_extra_features)
    }
    
    # Evaluate methods
    results = evaluate_feature_selection_methods(methods_results, original_X, y)
    
    # Best method
    best_result = results[0]
    
    # Feature overlap analysis
    analyze_feature_overlap(methods_results)
    
    # Create submission
    submission, filename = create_feature_selection_submission(
        best_result, methods_results, original_X, y, original_X_test, test_features
    )
    
    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv('feature_selection_results.csv', index=False)
    
    print(f"\n✅ Feature selection tamamlandı!")
    print(f"📁 Dosyalar:")
    print(f"   - {filename}")
    print(f"   - feature_selection_results.csv")
    
    print(f"\n🎯 FINAL FEATURE SELECTION PERFORMANCE:")
    print(f"   Best Method: {best_result['method']}")
    print(f"   Best MSE: {best_result['mse']:.2f}")
    print(f"   Features used: {best_result['n_features']}")
    
    baseline_mse = 257.96
    improvement = best_result.get('vs_baseline', 0)
    
    if improvement > 0:
        print(f"   🎉 IMPROVEMENT: {improvement:.1f}% better than baseline!")
    else:
        print(f"   📉 Still behind baseline by {abs(improvement):.1f}%")
    
    print(f"\n📊 Original vs Selected:")
    original_result = [r for r in results if r['method'] == 'Original'][0]
    print(f"   Original ({original_result['n_features']} features): {original_result['mse']:.2f} MSE")
    print(f"   Selected ({best_result['n_features']} features): {best_result['mse']:.2f} MSE")
    
    if best_result['method'] != 'Original':
        vs_original = best_result.get('vs_original', 0)
        if vs_original > 0:
            print(f"   Selection improvement: {vs_original:.1f}% better")
        else:
            print(f"   Selection effect: {vs_original:.1f}% worse")

if __name__ == "__main__":
    main()
