#!/usr/bin/env python3
"""
Datathon 2025 - Week 2, Adım 3: Interaction Features
====================================================

Bu script kritik feature kombinasyonları oluşturarak
model performansını artırmayı hedefler:
- High-impact feature interactions
- Domain-specific combinations
- Polynomial features
- Feature selection ile optimize edilmiş interactions
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.feature_selection import SelectKBest, f_regression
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

def prepare_data(train_features, test_features):
    """Veri hazırlama ve ortak features seçimi"""
    print("\n🔧 VERİ HAZIRLAMA")
    print("=" * 40)
    
    # Ortak features seç
    exclude_cols = ['user_session', 'user_id', 'session_value', 'first_event_time', 'last_event_time']
    
    train_cols = set(train_features.columns)
    test_cols = set(test_features.columns)
    common_cols = train_cols.intersection(test_cols)
    
    feature_cols = [col for col in common_cols if col not in exclude_cols]
    feature_cols = [col for col in feature_cols if train_features[col].dtype in ['int64', 'float64']]
    
    X_train = train_features[feature_cols]
    y_train = train_features['session_value']
    X_test = test_features[feature_cols]
    
    # Missing values
    if X_train.isnull().sum().sum() > 0 or X_test.isnull().sum().sum() > 0:
        from sklearn.impute import SimpleImputer
        imputer = SimpleImputer(strategy='median')
        X_train = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
        X_test = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns, index=X_test.index)
    
    print(f"📊 Ortak features: {len(feature_cols)}")
    print(f"📏 Train samples: {len(X_train):,}")
    print(f"📏 Test samples: {len(X_test):,}")
    
    return X_train, y_train, X_test, feature_cols

def identify_high_impact_features(X_train, y_train, feature_cols, top_k=15):
    """En yüksek impact'li features'ı belirle"""
    print(f"\n🎯 HIGH-IMPACT FEATURES")
    print("=" * 40)
    
    # Feature importance ile en önemli features'ı bul
    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    top_features = feature_importance.head(top_k)['feature'].tolist()
    
    print(f"🔝 Top {top_k} high-impact features:")
    for i, (_, row) in enumerate(feature_importance.head(top_k).iterrows(), 1):
        print(f"   {i:2d}. {row['feature']:<30}: {row['importance']:.4f}")
    
    return top_features, feature_importance

def create_domain_specific_interactions(X_train, X_test):
    """E-ticaret domain bilgisi ile interaction features oluştur"""
    print(f"\n🛒 DOMAIN-SPECIFIC INTERACTIONS")
    print("=" * 40)
    
    interactions = {}
    
    # 1. Purchase power interactions
    if 'count_buy' in X_train.columns and 'unique_products' in X_train.columns:
        interactions['buy_power'] = X_train['count_buy'] * X_train['unique_products']
        print("✅ Buy Power: count_buy × unique_products")
    
    # 2. Shopping intensity
    if 'total_events' in X_train.columns and 'session_duration_minutes' in X_train.columns:
        # Önce zero division'ı önle
        duration_safe = X_train['session_duration_minutes'].replace(0, 0.01)
        interactions['shopping_intensity'] = X_train['total_events'] / duration_safe
        print("✅ Shopping Intensity: total_events ÷ session_duration")
    
    # 3. Conversion efficiency
    if 'count_buy' in X_train.columns and 'total_events' in X_train.columns:
        total_events_safe = X_train['total_events'].replace(0, 1)
        interactions['conversion_efficiency'] = X_train['count_buy'] / total_events_safe
        print("✅ Conversion Efficiency: count_buy ÷ total_events")
    
    # 4. Product exploration
    if 'unique_products' in X_train.columns and 'unique_categories' in X_train.columns:
        interactions['product_exploration'] = X_train['unique_products'] * X_train['unique_categories']
        print("✅ Product Exploration: unique_products × unique_categories")
    
    # 5. Weekend premium effect
    if 'is_weekend' in X_train.columns and 'unique_products' in X_train.columns:
        interactions['weekend_premium'] = X_train['is_weekend'] * X_train['unique_products']
        print("✅ Weekend Premium: is_weekend × unique_products")
    
    # 6. User engagement level
    if 'user_events_per_session' in X_train.columns and 'unique_event_types' in X_train.columns:
        interactions['user_engagement'] = X_train['user_events_per_session'] * X_train['unique_event_types']
        print("✅ User Engagement: user_events_per_session × unique_event_types")
    
    # 7. Cart behavior complexity
    if 'count_add_cart' in X_train.columns and 'count_remove_cart' in X_train.columns:
        interactions['cart_complexity'] = X_train['count_add_cart'] - X_train['count_remove_cart']
        print("✅ Cart Complexity: count_add_cart - count_remove_cart")
    
    # Test set için aynı interactions'ı oluştur
    test_interactions = {}
    for name, formula in interactions.items():
        try:
            if name == 'shopping_intensity' and 'session_duration_minutes' in X_test.columns:
                duration_safe = X_test['session_duration_minutes'].replace(0, 0.01)
                test_interactions[name] = X_test['total_events'] / duration_safe
            elif name == 'conversion_efficiency' and 'total_events' in X_test.columns:
                total_events_safe = X_test['total_events'].replace(0, 1)
                test_interactions[name] = X_test['count_buy'] / total_events_safe
            elif name == 'cart_complexity':
                test_interactions[name] = X_test['count_add_cart'] - X_test['count_remove_cart']
            else:
                # Other multiplicative interactions
                if 'buy_power' == name:
                    test_interactions[name] = X_test['count_buy'] * X_test['unique_products']
                elif 'product_exploration' == name:
                    test_interactions[name] = X_test['unique_products'] * X_test['unique_categories']
                elif 'weekend_premium' == name:
                    test_interactions[name] = X_test['is_weekend'] * X_test['unique_products']
                elif 'user_engagement' == name:
                    test_interactions[name] = X_test['user_events_per_session'] * X_test['unique_event_types']
        except KeyError:
            print(f"   ⚠️ {name} test set'te oluşturulamadı")
            continue
    
    print(f"📊 Oluşturulan interactions: {len(interactions)} (train), {len(test_interactions)} (test)")
    
    return interactions, test_interactions

def create_polynomial_interactions(X_train, X_test, top_features, degree=2, max_features=10):
    """Top features için polynomial interactions"""
    print(f"\n📐 POLYNOMIAL INTERACTIONS")
    print("=" * 40)
    
    # Sadece top features ile polynomial features oluştur
    X_top_train = X_train[top_features[:max_features]]
    X_top_test = X_test[top_features[:max_features]]
    
    poly = PolynomialFeatures(degree=degree, interaction_only=True, include_bias=False)
    
    # Fit on train, transform both
    X_poly_train = poly.fit_transform(X_top_train)
    X_poly_test = poly.transform(X_top_test)
    
    # Feature names
    poly_feature_names = poly.get_feature_names_out(top_features[:max_features])
    
    # Sadece interaction terms (degree > 1)
    interaction_mask = [degree > 1 for degree in [sum(powers) for powers in poly.powers_]]
    
    X_poly_train_interactions = X_poly_train[:, interaction_mask]
    X_poly_test_interactions = X_poly_test[:, interaction_mask]
    interaction_names = poly_feature_names[interaction_mask]
    
    print(f"📊 Input features: {len(top_features[:max_features])}")
    print(f"📊 Polynomial interactions: {len(interaction_names)}")
    print(f"📋 Example interactions:")
    for i, name in enumerate(interaction_names[:5]):
        print(f"   {i+1}. {name}")
    if len(interaction_names) > 5:
        print(f"   ... ve {len(interaction_names)-5} tane daha")
    
    return X_poly_train_interactions, X_poly_test_interactions, interaction_names

def select_best_interactions(X_train_orig, X_interactions_train, y_train, k=20):
    """En iyi interactions'ı seç"""
    print(f"\n🎯 INTERACTION SELECTION")
    print("=" * 40)
    
    if X_interactions_train.shape[1] == 0:
        print("⚠️ Hiç interaction feature yok, selection yapılamıyor")
        return np.array([]).reshape(X_train_orig.shape[0], 0), [], np.array([])
    
    # Feature selection
    selector = SelectKBest(score_func=f_regression, k=min(k, X_interactions_train.shape[1]))
    X_selected = selector.fit_transform(X_interactions_train, y_train)
    
    # Seçilen feature indices
    selected_indices = selector.get_support(indices=True)
    
    print(f"📊 Total interactions: {X_interactions_train.shape[1]}")
    print(f"📊 Selected interactions: {len(selected_indices)}")
    print(f"📊 Selection ratio: {len(selected_indices)/X_interactions_train.shape[1]*100:.1f}%")
    
    # F-scores
    f_scores = selector.scores_[selected_indices]
    print(f"📈 F-score range: {f_scores.min():.2f} - {f_scores.max():.2f}")
    
    return X_selected, selected_indices, f_scores

def combine_features_and_evaluate(X_train, X_test, y_train, 
                                  domain_interactions_train, domain_interactions_test,
                                  poly_interactions_train, poly_interactions_test,
                                  poly_names, selected_indices):
    """Tüm features'ı combine edip evaluate et"""
    print(f"\n🔗 FEATURE COMBINATION & EVALUATION")
    print("=" * 50)
    
    # Original features
    X_train_combined = X_train.copy()
    X_test_combined = X_test.copy()
    
    # Domain interactions ekle
    for name, values in domain_interactions_train.items():
        X_train_combined[f'interaction_{name}'] = values
    
    for name, values in domain_interactions_test.items():
        if name in domain_interactions_train:  # Sadece train'de de olan interactions
            X_test_combined[f'interaction_{name}'] = values
    
    # Selected polynomial interactions ekle
    if len(selected_indices) > 0:
        selected_poly_names = [poly_names[i] for i in selected_indices]
        selected_poly_train = poly_interactions_train[:, selected_indices]
        selected_poly_test = poly_interactions_test[:, selected_indices]
        
        for i, name in enumerate(selected_poly_names):
            X_train_combined[f'poly_{name}'] = selected_poly_train[:, i]
            X_test_combined[f'poly_{name}'] = selected_poly_test[:, i]
    
    print(f"📊 Final feature count:")
    print(f"   Original: {X_train.shape[1]}")
    print(f"   Domain interactions: {len(domain_interactions_train)}")
    print(f"   Polynomial interactions: {len(selected_indices)}")
    print(f"   Total: {X_train_combined.shape[1]}")
    
    # Model evaluation
    X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
        X_train_combined, y_train, test_size=0.2, random_state=42
    )
    
    models = {
        'RandomForest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
        'Ridge': Ridge(alpha=10.0, random_state=42)
    }
    
    results = []
    
    for model_name, model in models.items():
        print(f"\n🔄 {model_name} with interactions:")
        
        # Train ve evaluate
        model.fit(X_train_split, y_train_split)
        y_pred = model.predict(X_val_split)
        
        mse = mean_squared_error(y_val_split, y_pred)
        r2 = r2_score(y_val_split, y_pred)
        
        print(f"   MSE: {mse:.2f}")
        print(f"   R²:  {r2:.4f}")
        
        results.append({
            'model': model_name,
            'mse': mse,
            'r2': r2,
            'trained_model': model
        })
    
    # Baseline ile karşılaştırma
    print(f"\n📊 BASELINE COMPARISON:")
    
    # Baseline (sadece original features)
    for model_name, model in models.items():
        model_baseline = model.__class__(**model.get_params())
        model_baseline.fit(X_train_split.iloc[:, :X_train.shape[1]], y_train_split)
        y_pred_baseline = model_baseline.predict(X_val_split.iloc[:, :X_train.shape[1]])
        
        mse_baseline = mean_squared_error(y_val_split, y_pred_baseline)
        
        # Improvement hesapla
        current_result = next(r for r in results if r['model'] == model_name)
        improvement = (mse_baseline - current_result['mse']) / mse_baseline * 100
        
        print(f"   {model_name}:")
        print(f"      Baseline MSE: {mse_baseline:.2f}")
        print(f"      With interactions MSE: {current_result['mse']:.2f}")
        print(f"      Improvement: {improvement:.1f}%")
    
    return X_train_combined, X_test_combined, results

def create_final_submission(best_model, X_train_combined, y_train, X_test_combined, test_features):
    """Final submission oluştur"""
    print(f"\n📤 FINAL SUBMISSION WITH INTERACTIONS")
    print("=" * 50)
    
    # Full train data ile retrain
    best_model.fit(X_train_combined, y_train)
    
    # Test predictions
    y_test_pred = best_model.predict(X_test_combined)
    
    # Negatif değerleri 0 yap
    y_test_pred = np.clip(y_test_pred, 0, None)
    
    # Submission
    submission = pd.DataFrame({
        'user_session': test_features['user_session'],
        'session_value': y_test_pred
    })
    
    submission.to_csv('interaction_features_submission.csv', index=False)
    
    print(f"✅ Submission kaydedildi: interaction_features_submission.csv")
    print(f"   Prediction stats:")
    print(f"      Min:  {y_test_pred.min():.2f}")
    print(f"      Max:  {y_test_pred.max():.2f}")
    print(f"      Mean: {y_test_pred.mean():.2f}")
    print(f"      Std:  {y_test_pred.std():.2f}")
    
    return submission

def main():
    """Ana fonksiyon"""
    print("🚀 Week 2 - Adım 3: Interaction Features")
    print("=" * 60)
    
    # Veri yükle
    train_features, test_features = load_data()
    
    # Veri hazırla
    X_train, y_train, X_test, feature_cols = prepare_data(train_features, test_features)
    
    # High-impact features belirle
    top_features, feature_importance = identify_high_impact_features(X_train, y_train, feature_cols)
    
    # Domain-specific interactions
    domain_interactions_train, domain_interactions_test = create_domain_specific_interactions(X_train, X_test)
    
    # Polynomial interactions
    poly_interactions_train, poly_interactions_test, poly_names = create_polynomial_interactions(
        X_train, X_test, top_features, degree=2, max_features=8
    )
    
    # Best interactions seç
    selected_poly_train, selected_indices, f_scores = select_best_interactions(
        X_train, poly_interactions_train, y_train, k=15
    )
    
    # Features combine et ve evaluate et
    X_train_combined, X_test_combined, results = combine_features_and_evaluate(
        X_train, X_test, y_train,
        domain_interactions_train, domain_interactions_test,
        poly_interactions_train, poly_interactions_test,
        poly_names, selected_indices
    )
    
    # En iyi modeli seç
    best_result = min(results, key=lambda x: x['mse'])
    
    print(f"\n🏆 EN İYİ MODEL: {best_result['model']}")
    print(f"   MSE: {best_result['mse']:.2f}")
    print(f"   R²: {best_result['r2']:.4f}")
    
    # Final submission
    submission = create_final_submission(
        best_result['trained_model'], X_train_combined, y_train, X_test_combined, test_features
    )
    
    # Sonuçları kaydet
    results_df = pd.DataFrame(results)
    results_df.to_csv('interaction_features_results.csv', index=False)
    
    feature_importance.to_csv('interaction_feature_importance.csv', index=False)
    
    print(f"\n✅ Interaction features tamamlandı!")
    print(f"📁 Dosyalar:")
    print(f"   - interaction_features_submission.csv")
    print(f"   - interaction_features_results.csv")
    print(f"   - interaction_feature_importance.csv")

if __name__ == "__main__":
    main()
