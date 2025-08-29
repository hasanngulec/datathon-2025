#!/usr/bin/env python3
"""
Datathon 2025 - Week 2, Adım 1: Robust Validation Stratejisi
============================================================

Bu script güvenilir model evaluation ve overfitting kontrolü için
gelişmiş validation stratejileri kurar:
- Time-based validation split
- Stratified validation split  
- Cross-validation setup
- Holdout validation
- Validation consistency check
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import (
    train_test_split, 
    StratifiedKFold, 
    TimeSeriesSplit,
    cross_val_score,
    validation_curve
)
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import KBinsDiscretizer
import warnings
warnings.filterwarnings('ignore')

def load_data():
    """Train features ve test features'ları yükler"""
    print("📁 Veri setleri yükleniyor...")
    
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

def prepare_data_for_validation(train_features):
    """Validation için veri hazırlığı"""
    print("\n🔧 VERİ HAZIRLAMA - VALIDATION İÇİN")
    print("=" * 60)
    
    # Target ve feature columns
    target_col = 'session_value'
    exclude_cols = ['user_session', 'user_id', 'session_value', 'first_event_time', 'last_event_time']
    
    # Numeric features seç
    temp_X = train_features[[col for col in train_features.columns if col not in exclude_cols]]
    feature_cols = temp_X.select_dtypes(include=[np.number]).columns.tolist()
    
    X = train_features[feature_cols]
    y = train_features[target_col]
    
    # Missing values kontrolü ve doldurma
    if X.isnull().sum().sum() > 0:
        from sklearn.impute import SimpleImputer
        imputer = SimpleImputer(strategy='median')
        X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)
    
    print(f"📊 Features: {len(feature_cols)}")
    print(f"🎯 Target: {target_col}")
    print(f"📏 Samples: {len(X):,}")
    
    return X, y, feature_cols

def create_temporal_validation(train_features, X, y):
    """Time-based validation split oluşturur"""
    print(f"\n⏰ TEMPORAL VALIDATION STRATEJİSİ")
    print("=" * 60)
    
    # Train features'dan temporal bilgi al
    if 'first_event_time' in train_features.columns:
        temporal_data = train_features[['user_session', 'first_event_time']].copy()
        temporal_data['first_event_time'] = pd.to_datetime(temporal_data['first_event_time'])
        temporal_data['day'] = temporal_data['first_event_time'].dt.day
        
        # X ile merge et
        X_with_time = X.copy()
        X_with_time['user_session'] = train_features['user_session']
        X_with_time = X_with_time.merge(temporal_data[['user_session', 'day']], on='user_session', how='left')
        
        # Temporal split: İlk 16 gün train, son 5 gün validation
        print("📅 Temporal split stratejisi:")
        print("   Train: Gün 1-16 (ilk 16 gün)")
        print("   Valid: Gün 17-21 (son 5 gün)")
        
        train_mask = X_with_time['day'] <= 16
        val_mask = X_with_time['day'] > 16
        
        X_temp_train = X[train_mask]
        X_temp_val = X[val_mask]
        y_temp_train = y[train_mask]
        y_temp_val = y[val_mask]
        
        print(f"\n📊 Temporal split sonuçları:")
        print(f"   Train: {len(X_temp_train):,} samples ({len(X_temp_train)/len(X)*100:.1f}%)")
        print(f"   Valid: {len(X_temp_val):,} samples ({len(X_temp_val)/len(X)*100:.1f}%)")
        
        # Temporal drift analizi
        print(f"\n🔍 Temporal drift analizi:")
        train_mean = y_temp_train.mean()
        val_mean = y_temp_val.mean()
        drift_ratio = val_mean / train_mean
        
        print(f"   Train period mean session_value: {train_mean:.2f}")
        print(f"   Valid period mean session_value: {val_mean:.2f}")
        print(f"   Temporal drift ratio: {drift_ratio:.3f}")
        
        if abs(drift_ratio - 1.0) > 0.1:
            print("   ⚠️ Önemli temporal drift tespit edildi!")
        else:
            print("   ✅ Temporal drift minimal")
        
        return X_temp_train, X_temp_val, y_temp_train, y_temp_val, drift_ratio
    
    else:
        print("⚠️ Temporal bilgi bulunamadı, random split kullanılacak")
        return train_test_split(X, y, test_size=0.25, random_state=42)

def create_stratified_validation(X, y):
    """Stratified validation split oluşturur"""
    print(f"\n📊 STRATIFIED VALIDATION STRATEJİSİ")
    print("=" * 60)
    
    # Session value'yu bins'e böl (stratification için)
    discretizer = KBinsDiscretizer(n_bins=5, encode='ordinal', strategy='quantile')
    y_binned = discretizer.fit_transform(y.values.reshape(-1, 1)).flatten()
    
    # Bin distribution'ı göster
    unique, counts = np.unique(y_binned, return_counts=True)
    print("📈 Session value quantile bins:")
    for i, (bin_id, count) in enumerate(zip(unique, counts)):
        bin_range = discretizer.bin_edges_[0][int(bin_id):int(bin_id)+2]
        print(f"   Bin {int(bin_id)}: {bin_range[0]:.1f}-{bin_range[1]:.1f} TL ({count:,} samples, {count/len(y)*100:.1f}%)")
    
    # Stratified split
    X_strat_train, X_strat_val, y_strat_train, y_strat_val = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y_binned
    )
    
    print(f"\n📊 Stratified split sonuçları:")
    print(f"   Train: {len(X_strat_train):,} samples ({len(X_strat_train)/len(X)*100:.1f}%)")
    print(f"   Valid: {len(X_strat_val):,} samples ({len(X_strat_val)/len(X)*100:.1f}%)")
    
    # Distribution check
    y_train_binned = discretizer.transform(y_strat_train.values.reshape(-1, 1)).flatten()
    y_val_binned = discretizer.transform(y_strat_val.values.reshape(-1, 1)).flatten()
    
    print(f"\n🔍 Stratification kalitesi:")
    for bin_id in unique:
        train_pct = (y_train_binned == bin_id).mean() * 100
        val_pct = (y_val_binned == bin_id).mean() * 100
        print(f"   Bin {int(bin_id)}: Train {train_pct:.1f}% vs Valid {val_pct:.1f}% (fark: {abs(train_pct-val_pct):.1f}%)")
    
    return X_strat_train, X_strat_val, y_strat_train, y_strat_val, discretizer

def setup_cross_validation(X, y):
    """Cross-validation stratejileri kurar"""
    print(f"\n🔄 CROSS-VALIDATION SETUP")
    print("=" * 60)
    
    # Stratified K-Fold CV setup
    discretizer = KBinsDiscretizer(n_bins=5, encode='ordinal', strategy='quantile')
    y_binned = discretizer.fit_transform(y.values.reshape(-1, 1)).flatten()
    
    cv_strategies = {
        'StratifiedKFold': StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        'TimeSeriesSplit': TimeSeriesSplit(n_splits=5),
    }
    
    print("🔧 Cross-validation stratejileri:")
    for name, cv in cv_strategies.items():
        print(f"   {name}: {cv.n_splits} splits")
    
    return cv_strategies, y_binned

def validate_models_comprehensive(X, y, cv_strategies, y_binned):
    """Comprehensive model validation"""
    print(f"\n🤖 COMPREHENSIVE MODEL VALIDATION")
    print("=" * 60)
    
    # Test edilecek modeller
    models = {
        'RandomForest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
        'Ridge': Ridge(alpha=10.0, random_state=42)
    }
    
    validation_results = []
    
    for model_name, model in models.items():
        print(f"\n🔄 {model_name} validation:")
        
        for cv_name, cv in cv_strategies.items():
            print(f"   📊 {cv_name}:")
            
            try:
                if cv_name == 'StratifiedKFold':
                    # Stratified CV için binned target kullan
                    scores = cross_val_score(model, X, y, cv=cv, scoring='neg_mean_squared_error', n_jobs=-1)
                else:
                    # Time series CV için normal target
                    scores = cross_val_score(model, X, y, cv=cv, scoring='neg_mean_squared_error', n_jobs=-1)
                
                mse_scores = -scores
                mean_mse = mse_scores.mean()
                std_mse = mse_scores.std()
                
                print(f"      MSE: {mean_mse:.2f} ± {std_mse:.2f}")
                print(f"      RMSE: {np.sqrt(mean_mse):.2f} ± {np.sqrt(std_mse):.2f}")
                print(f"      CV Score Range: {mse_scores.min():.2f} - {mse_scores.max():.2f}")
                
                validation_results.append({
                    'model': model_name,
                    'cv_strategy': cv_name,
                    'mean_mse': mean_mse,
                    'std_mse': std_mse,
                    'cv_scores': mse_scores
                })
                
            except Exception as e:
                print(f"      ❌ Error: {e}")
    
    return validation_results

def analyze_validation_consistency(validation_results):
    """Validation sonuçlarının tutarlılığını analiz eder"""
    print(f"\n📊 VALIDATION CONSISTENCY ANALİZİ")
    print("=" * 60)
    
    results_df = pd.DataFrame([
        {
            'Model': r['model'],
            'CV_Strategy': r['cv_strategy'],
            'Mean_MSE': r['mean_mse'],
            'Std_MSE': r['std_mse'],
            'CV_Stability': r['std_mse'] / r['mean_mse']  # Coefficient of variation
        }
        for r in validation_results
    ])
    
    print("🔍 Validation results summary:")
    print(results_df.round(3))
    
    print(f"\n💡 Validation insights:")
    
    # Model consistency analysis
    for model in results_df['Model'].unique():
        model_results = results_df[results_df['Model'] == model]
        mse_range = model_results['Mean_MSE'].max() - model_results['Mean_MSE'].min()
        avg_stability = model_results['CV_Stability'].mean()
        
        print(f"\n   🤖 {model}:")
        print(f"      MSE range across CV strategies: {mse_range:.2f}")
        print(f"      Average CV stability (std/mean): {avg_stability:.3f}")
        
        if avg_stability < 0.1:
            print(f"      ✅ Çok stabil cross-validation")
        elif avg_stability < 0.2:
            print(f"      ✅ Stabil cross-validation")
        else:
            print(f"      ⚠️ Yüksek varyans - overfitting riski")
    
    return results_df

def create_holdout_validation(X, y):
    """Final model evaluation için holdout set oluşturur"""
    print(f"\n🏁 HOLDOUT VALIDATION SET")
    print("=" * 60)
    
    # %15 holdout set ayır
    X_work, X_holdout, y_work, y_holdout = train_test_split(
        X, y, test_size=0.15, random_state=42, shuffle=True
    )
    
    print(f"📊 Holdout split:")
    print(f"   Working set: {len(X_work):,} samples ({len(X_work)/len(X)*100:.1f}%)")
    print(f"   Holdout set: {len(X_holdout):,} samples ({len(X_holdout)/len(X)*100:.1f}%)")
    
    # Distribution check
    print(f"\n🔍 Distribution check:")
    print(f"   Working set mean: {y_work.mean():.2f}")
    print(f"   Holdout set mean: {y_holdout.mean():.2f}")
    print(f"   Distribution similarity: {y_holdout.mean()/y_work.mean():.3f}")
    
    return X_work, X_holdout, y_work, y_holdout

def create_validation_visualizations(validation_results, y):
    """Validation sonuçlarını görselleştirir"""
    print(f"\n📊 VALIDATION VİZUALİZASYONLARI")
    print("=" * 60)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Validation Strategy Analysis', fontsize=16, fontweight='bold')
    
    # 1. CV Scores comparison
    models = list(set([r['model'] for r in validation_results]))
    cv_strategies = list(set([r['cv_strategy'] for r in validation_results]))
    
    x_pos = np.arange(len(models))
    width = 0.35
    
    for i, cv_strategy in enumerate(cv_strategies):
        scores = [r['mean_mse'] for r in validation_results if r['cv_strategy'] == cv_strategy]
        axes[0,0].bar(x_pos + i*width, scores, width, label=cv_strategy, alpha=0.7)
    
    axes[0,0].set_title('Cross-Validation MSE Comparison')
    axes[0,0].set_ylabel('MSE')
    axes[0,0].set_xticks(x_pos + width/2)
    axes[0,0].set_xticklabels(models)
    axes[0,0].legend()
    
    # 2. CV Stability (coefficient of variation)
    stability_data = []
    for model in models:
        for cv in cv_strategies:
            result = next((r for r in validation_results if r['model']==model and r['cv_strategy']==cv), None)
            if result:
                stability = result['std_mse'] / result['mean_mse']
                stability_data.append({'Model': model, 'CV': cv, 'Stability': stability})
    
    stability_df = pd.DataFrame(stability_data)
    pivot_stability = stability_df.pivot(index='Model', columns='CV', values='Stability')
    
    sns.heatmap(pivot_stability, annot=True, fmt='.3f', cmap='RdYlBu_r', ax=axes[0,1])
    axes[0,1].set_title('CV Stability (Lower is Better)')
    
    # 3. Session value distribution
    axes[1,0].hist(y, bins=50, alpha=0.7, edgecolor='black')
    axes[1,0].set_title('Session Value Distribution')
    axes[1,0].set_xlabel('Session Value')
    axes[1,0].set_ylabel('Frequency')
    axes[1,0].axvline(y.mean(), color='red', linestyle='--', label=f'Mean: {y.mean():.2f}')
    axes[1,0].axvline(y.median(), color='orange', linestyle='--', label=f'Median: {y.median():.2f}')
    axes[1,0].legend()
    
    # 4. CV Score distribution
    all_cv_scores = []
    labels = []
    for result in validation_results:
        all_cv_scores.extend(result['cv_scores'])
        labels.extend([f"{result['model']}-{result['cv_strategy']}"]*len(result['cv_scores']))
    
    unique_labels = list(set(labels))
    score_data = [list(result['cv_scores']) for result in validation_results]
    
    bp = axes[1,1].boxplot(score_data, labels=[f"{r['model']}-{r['cv_strategy']}" for r in validation_results])
    axes[1,1].set_title('CV Score Distribution')
    axes[1,1].set_ylabel('MSE')
    axes[1,1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('validation_strategy_analysis.png', dpi=300, bbox_inches='tight')
    print("✅ Görselleştirme kaydedildi: validation_strategy_analysis.png")
    plt.close()

def save_validation_results(validation_results, X_holdout, y_holdout):
    """Validation sonuçlarını kaydet"""
    print(f"\n💾 VALIDATION SONUÇLARINI KAYDETME")
    print("=" * 60)
    
    # Validation results DataFrame
    results_df = pd.DataFrame([
        {
            'model': r['model'],
            'cv_strategy': r['cv_strategy'],
            'mean_mse': r['mean_mse'],
            'std_mse': r['std_mse'],
            'cv_stability': r['std_mse'] / r['mean_mse'],
            'rmse': np.sqrt(r['mean_mse'])
        }
        for r in validation_results
    ])
    
    results_df.to_csv('validation_strategy_results.csv', index=False)
    print("✅ Validation results kaydedildi: validation_strategy_results.csv")
    
    # Holdout set kaydet
    holdout_data = pd.DataFrame(X_holdout)
    holdout_data['session_value'] = y_holdout
    holdout_data.to_csv('holdout_validation_set.csv', index=False)
    print("✅ Holdout set kaydedildi: holdout_validation_set.csv")
    
    # Validation strategy summary
    with open('validation_strategy_summary.txt', 'w') as f:
        f.write("DATATHON 2025 - VALIDATION STRATEGY SUMMARY\n")
        f.write("=" * 60 + "\n\n")
        
        f.write("🎯 VALIDATION OBJECTIVES:\n")
        f.write("- Overfitting kontrolü\n")
        f.write("- Model generalization assessment\n")
        f.write("- Robust performance estimation\n")
        f.write("- Temporal drift detection\n\n")
        
        f.write("📊 VALIDATION STRATEGIES:\n")
        f.write("1. Time-based validation (16 days train / 5 days valid)\n")
        f.write("2. Stratified validation (quantile-based stratification)\n")
        f.write("3. 5-fold Cross-validation (StratifiedKFold + TimeSeriesSplit)\n")
        f.write("4. Holdout validation (15% final evaluation)\n\n")
        
        f.write("🤖 MODEL VALIDATION RESULTS:\n")
        for _, row in results_df.iterrows():
            f.write(f"{row['model']} - {row['cv_strategy']}:\n")
            f.write(f"   MSE: {row['mean_mse']:.2f} ± {row['std_mse']:.2f}\n")
            f.write(f"   RMSE: {row['rmse']:.2f}\n")
            f.write(f"   CV Stability: {row['cv_stability']:.3f}\n\n")
        
        # Best strategy recommendation
        best_stable = results_df.loc[results_df['cv_stability'].idxmin()]
        best_performance = results_df.loc[results_df['mean_mse'].idxmin()]
        
        f.write("🏆 RECOMMENDATIONS:\n")
        f.write(f"Most stable: {best_stable['model']} - {best_stable['cv_strategy']} (stability: {best_stable['cv_stability']:.3f})\n")
        f.write(f"Best performance: {best_performance['model']} - {best_performance['cv_strategy']} (MSE: {best_performance['mean_mse']:.2f})\n")
    
    print("✅ Validation summary kaydedildi: validation_strategy_summary.txt")
    
    return results_df

def main():
    """Ana fonksiyon"""
    print("🚀 Datathon 2025 - Week 2, Adım 1: Robust Validation Strategy")
    print("=" * 70)
    
    # Veri yükle
    train_features, test_features = load_data()
    if train_features is None:
        return
    
    # Veri hazırlama
    X, y, feature_cols = prepare_data_for_validation(train_features)
    
    # Temporal validation
    X_temp_train, X_temp_val, y_temp_train, y_temp_val, drift_ratio = create_temporal_validation(
        train_features, X, y
    )
    
    # Stratified validation
    X_strat_train, X_strat_val, y_strat_train, y_strat_val, discretizer = create_stratified_validation(X, y)
    
    # Cross-validation setup
    cv_strategies, y_binned = setup_cross_validation(X, y)
    
    # Comprehensive model validation
    validation_results = validate_models_comprehensive(X, y, cv_strategies, y_binned)
    
    # Validation consistency analysis
    results_df = analyze_validation_consistency(validation_results)
    
    # Holdout validation
    X_work, X_holdout, y_work, y_holdout = create_holdout_validation(X, y)
    
    # Görselleştirmeler
    create_validation_visualizations(validation_results, y)
    
    # Sonuçları kaydet
    final_results = save_validation_results(validation_results, X_holdout, y_holdout)
    
    print(f"\n✅ Robust validation strategy kurulumu tamamlandı!")
    print(f"📁 Oluşturulan dosyalar:")
    print(f"   - validation_strategy_results.csv")
    print(f"   - holdout_validation_set.csv") 
    print(f"   - validation_strategy_summary.txt")
    print(f"   - validation_strategy_analysis.png")
    
    # Recommendations
    best_model = final_results.loc[final_results['mean_mse'].idxmin()]
    print(f"\n🏆 EN İYİ VALİDASYON STRATEJİSİ:")
    print(f"   Model: {best_model['model']}")
    print(f"   CV Strategy: {best_model['cv_strategy']}")
    print(f"   MSE: {best_model['mean_mse']:.2f} ± {best_model['std_mse']:.2f}")
    print(f"   Stability: {best_model['cv_stability']:.3f}")

if __name__ == "__main__":
    main()
