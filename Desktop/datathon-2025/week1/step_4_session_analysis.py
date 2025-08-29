#!/usr/bin/env python3
"""
Datathon 2025 - Adım 4: Session Value Detaylı Analizi
====================================================

Bu script session_value hedef değişkenini derinlemesine analiz eder.
Dağılım, istatistikler, segmentasyon ve görselleştirmeler yapar.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Görselleştirme ayarları
plt.rcParams['figure.figsize'] = (15, 10)
plt.rcParams['font.size'] = 11
sns.set_style("whitegrid")
sns.set_palette("husl")

def load_data():
    """Veri setini yükler"""
    print("📁 Train veri seti yükleniyor...")
    
    try:
        train_df = pd.read_csv('datasets/train.csv')
        train_df['event_time'] = pd.to_datetime(train_df['event_time'])
        print("✅ Veri seti başarıyla yüklendi!")
        return train_df
        
    except Exception as e:
        print(f"❌ Veri yükleme hatası: {e}")
        return None

def basic_statistics(df):
    """Temel istatistikleri analiz eder"""
    print(f"\n{'='*70}")
    print("📊 SESSION VALUE TEMEL İSTATİSTİKLER")
    print(f"{'='*70}")
    
    session_values = df['session_value']
    
    # Merkezi eğilim ölçüleri
    print("🎯 MERKEZI EĞİLİM ÖLÇÜLERİ:")
    print(f"   Ortalama (Mean)    : {session_values.mean():.2f}")
    print(f"   Medyan (Median)    : {session_values.median():.2f}")
    print(f"   Mod (Mode)         : {session_values.mode().iloc[0]:.2f}")
    print(f"   Geometrik Ortalama : {stats.gmean(session_values):.2f}")
    print(f"   Harmonik Ortalama  : {stats.hmean(session_values):.2f}")
    
    # Yayılım ölçüleri
    print(f"\n📏 YAYILIM ÖLÇÜLERİ:")
    print(f"   Standart Sapma     : {session_values.std():.2f}")
    print(f"   Varyans            : {session_values.var():.2f}")
    print(f"   Ranj (Max-Min)     : {session_values.max() - session_values.min():.2f}")
    print(f"   IQR (Q3-Q1)        : {session_values.quantile(0.75) - session_values.quantile(0.25):.2f}")
    print(f"   Değişim Katsayısı  : {(session_values.std()/session_values.mean())*100:.2f}%")
    
    # Şekil ölçüleri
    print(f"\n📐 ŞEKİL ÖLÇÜLERİ:")
    skewness = stats.skew(session_values)
    kurtosis = stats.kurtosis(session_values)
    print(f"   Çarpıklık (Skewness): {skewness:.3f}")
    print(f"   Basıklık (Kurtosis) : {kurtosis:.3f}")
    
    # Çarpıklık yorumu
    if skewness > 1:
        skew_desc = "Güçlü sağa çarpık"
    elif skewness > 0.5:
        skew_desc = "Orta sağa çarpık"
    elif skewness > -0.5:
        skew_desc = "Yaklaşık simetrik"
    elif skewness > -1:
        skew_desc = "Orta sola çarpık"
    else:
        skew_desc = "Güçlü sola çarpık"
    
    print(f"   Çarpıklık Yorumu    : {skew_desc}")
    
    return {
        'mean': session_values.mean(),
        'median': session_values.median(),
        'std': session_values.std(),
        'skewness': skewness,
        'kurtosis': kurtosis
    }

def percentile_analysis(df):
    """Detaylı percentile analizi"""
    print(f"\n{'='*70}")
    print("📈 PERCENTILE ANALİZİ")
    print(f"{'='*70}")
    
    session_values = df['session_value']
    
    # Detaylı percentile'lar
    percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99, 99.5, 99.9]
    
    print("🎯 PERCENTILE DEĞERLERI:")
    for p in percentiles:
        value = session_values.quantile(p/100)
        count_above = (session_values > value).sum()
        print(f"   {p:>5.1f}%: {value:>8.2f} ({count_above:>6,} değer üstünde)")
    
    # Quintile analizi
    print(f"\n🏆 QUINTILE ANALİZİ:")
    quintiles = [20, 40, 60, 80, 100]
    quintile_labels = ["En Düşük 20%", "Alt-Orta 20%", "Orta 20%", "Üst-Orta 20%", "En Yüksek 20%"]
    
    for i, (q, label) in enumerate(zip(quintiles, quintile_labels)):
        if i == 0:
            mask = session_values <= session_values.quantile(q/100)
        else:
            mask = (session_values > session_values.quantile(quintiles[i-1]/100)) & \
                   (session_values <= session_values.quantile(q/100))
        
        count = mask.sum()
        mean_val = session_values[mask].mean()
        print(f"   {label:<15}: {count:>6,} session, ortalama: {mean_val:>7.2f}")

def distribution_analysis(df):
    """Dağılım analizi"""
    print(f"\n{'='*70}")
    print("📊 DAĞILIM ANALİZİ")
    print(f"{'='*70}")
    
    session_values = df['session_value']
    
    # Normallik testleri
    print("🧪 NORMALLİK TESTLERİ:")
    
    # Shapiro-Wilk (küçük sample için)
    sample_size = min(5000, len(session_values))
    sample_data = session_values.sample(sample_size, random_state=42)
    
    shapiro_stat, shapiro_p = stats.shapiro(sample_data)
    print(f"   Shapiro-Wilk Test  : Statistic={shapiro_stat:.4f}, p-value={shapiro_p:.2e}")
    
    # Kolmogorov-Smirnov
    ks_stat, ks_p = stats.kstest(session_values, 'norm', 
                                  args=(session_values.mean(), session_values.std()))
    print(f"   Kolmogorov-Smirnov : Statistic={ks_stat:.4f}, p-value={ks_p:.2e}")
    
    # Anderson-Darling
    ad_stat, ad_critical, ad_significance = stats.anderson(session_values, dist='norm')
    print(f"   Anderson-Darling   : Statistic={ad_stat:.4f}")
    
    # Dağılım türü testi
    print(f"\n🔍 DAĞILIM TÜRLERİ TESTİ:")
    
    # Log-normal test
    log_values = np.log(session_values)
    log_shapiro_stat, log_shapiro_p = stats.shapiro(log_values.sample(sample_size, random_state=42))
    print(f"   Log-Normal Test    : p-value={log_shapiro_p:.2e}")
    
    # Exponential test
    exp_ks_stat, exp_ks_p = stats.kstest(session_values, 'expon', 
                                          args=(session_values.min(), session_values.mean() - session_values.min()))
    print(f"   Exponential Test   : p-value={exp_ks_p:.2e}")
    
    # Gamma test
    gamma_params = stats.gamma.fit(session_values)
    gamma_ks_stat, gamma_ks_p = stats.kstest(session_values, 'gamma', args=gamma_params)
    print(f"   Gamma Test         : p-value={gamma_ks_p:.2e}")

def segment_analysis(df):
    """Session value segmentasyon analizi"""
    print(f"\n{'='*70}")
    print("🎯 SESSION VALUE SEGMENTASYON")
    print(f"{'='*70}")
    
    session_values = df['session_value']
    
    # Özel segmentler
    segments = {
        'Micro (≤10)': session_values <= 10,
        'Low (10-25)': (session_values > 10) & (session_values <= 25),
        'Medium (25-50)': (session_values > 25) & (session_values <= 50),
        'High (50-100)': (session_values > 50) & (session_values <= 100),
        'Premium (100-200)': (session_values > 100) & (session_values <= 200),
        'VIP (200+)': session_values > 200
    }
    
    print("💰 DEĞER SEGMENTLERİ:")
    total_sessions = len(df)
    
    for segment_name, mask in segments.items():
        count = mask.sum()
        percentage = (count / total_sessions) * 100
        mean_value = session_values[mask].mean() if count > 0 else 0
        median_value = session_values[mask].median() if count > 0 else 0
        
        print(f"   {segment_name:<18}: {count:>6,} ({percentage:>5.1f}%) - "
              f"Ort: {mean_value:>6.1f}, Med: {median_value:>6.1f}")
    
    # Event pattern segmentasyon
    print(f"\n🔄 EVENT PATTERN SEGMENTLERİ:")
    session_stats = df.groupby('user_session').agg({
        'session_value': 'first',
        'event_type': 'count'
    }).rename(columns={'event_type': 'event_count'})
    
    # Event sayısına göre segmentler
    event_segments = {
        'Single Event (1)': session_stats['event_count'] == 1,
        'Few Events (2-3)': (session_stats['event_count'] >= 2) & (session_stats['event_count'] <= 3),
        'Multiple Events (4-10)': (session_stats['event_count'] >= 4) & (session_stats['event_count'] <= 10),
        'Many Events (11+)': session_stats['event_count'] > 10
    }
    
    for segment_name, mask in event_segments.items():
        count = mask.sum()
        percentage = (count / len(session_stats)) * 100
        mean_value = session_stats.loc[mask, 'session_value'].mean() if count > 0 else 0
        
        print(f"   {segment_name:<20}: {count:>6,} ({percentage:>5.1f}%) - "
              f"Ort session value: {mean_value:>6.1f}")

def create_visualizations(df):
    """Session value görselleştirmeleri oluşturur"""
    print(f"\n📊 Görselleştirmeler oluşturuluyor...")
    
    session_values = df['session_value']
    
    # Ana görselleştirme
    fig, axes = plt.subplots(3, 3, figsize=(20, 15))
    fig.suptitle('Session Value Detaylı Analizi', fontsize=16, fontweight='bold')
    
    # 1. Histogram
    axes[0,0].hist(session_values, bins=100, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0,0].set_title('Session Value Dağılımı')
    axes[0,0].set_xlabel('Session Value')
    axes[0,0].set_ylabel('Frekans')
    axes[0,0].grid(True, alpha=0.3)
    
    # 2. Log-scale histogram
    axes[0,1].hist(np.log1p(session_values), bins=100, alpha=0.7, color='lightgreen', edgecolor='black')
    axes[0,1].set_title('Log-Scale Dağılım')
    axes[0,1].set_xlabel('Log(Session Value + 1)')
    axes[0,1].set_ylabel('Frekans')
    axes[0,1].grid(True, alpha=0.3)
    
    # 3. Box plot
    axes[0,2].boxplot(session_values, patch_artist=True, 
                      boxprops=dict(facecolor='lightcoral', alpha=0.7))
    axes[0,2].set_title('Box Plot')
    axes[0,2].set_ylabel('Session Value')
    axes[0,2].grid(True, alpha=0.3)
    
    # 4. Violin plot
    axes[1,0].violinplot(session_values, showmeans=True, showmedians=True)
    axes[1,0].set_title('Violin Plot')
    axes[1,0].set_ylabel('Session Value')
    axes[1,0].grid(True, alpha=0.3)
    
    # 5. Q-Q plot
    stats.probplot(session_values, dist="norm", plot=axes[1,1])
    axes[1,1].set_title('Q-Q Plot (Normal)')
    axes[1,1].grid(True, alpha=0.3)
    
    # 6. CDF
    sorted_values = np.sort(session_values)
    y_vals = np.arange(1, len(sorted_values) + 1) / len(sorted_values)
    axes[1,2].plot(sorted_values, y_vals, color='purple', linewidth=2)
    axes[1,2].set_title('Kümülatif Dağılım (CDF)')
    axes[1,2].set_xlabel('Session Value')
    axes[1,2].set_ylabel('Kümülatif Olasılık')
    axes[1,2].grid(True, alpha=0.3)
    
    # 7. Percentile plot
    percentiles = np.arange(1, 100)
    percentile_values = [session_values.quantile(p/100) for p in percentiles]
    axes[2,0].plot(percentiles, percentile_values, color='orange', linewidth=2)
    axes[2,0].set_title('Percentile Plot')
    axes[2,0].set_xlabel('Percentile')
    axes[2,0].set_ylabel('Session Value')
    axes[2,0].grid(True, alpha=0.3)
    
    # 8. KDE plot
    axes[2,1].hist(session_values, bins=100, density=True, alpha=0.5, color='lightblue')
    session_values.plot.kde(ax=axes[2,1], color='red', linewidth=2)
    axes[2,1].set_title('KDE + Histogram')
    axes[2,1].set_xlabel('Session Value')
    axes[2,1].set_ylabel('Yoğunluk')
    axes[2,1].grid(True, alpha=0.3)
    
    # 9. Log-normal Q-Q plot
    stats.probplot(np.log(session_values), dist="norm", plot=axes[2,2])
    axes[2,2].set_title('Log Q-Q Plot')
    axes[2,2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('session_value_detailed_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Grafik kaydedildi: session_value_detailed_analysis.png")

def transformation_analysis(df):
    """Dönüşüm analizi"""
    print(f"\n{'='*70}")
    print("🔄 DÖNÜŞÜM ANALİZİ")
    print(f"{'='*70}")
    
    session_values = df['session_value']
    
    # Farklı dönüşümler
    transformations = {
        'Original': session_values,
        'Log': np.log(session_values),
        'Log1p': np.log1p(session_values),
        'Square Root': np.sqrt(session_values),
        'Box-Cox': None,
        'Yeo-Johnson': None
    }
    
    # Box-Cox dönüşümü
    try:
        boxcox_transformed, boxcox_lambda = stats.boxcox(session_values)
        transformations['Box-Cox'] = boxcox_transformed
        boxcox_lambda_val = boxcox_lambda
    except:
        boxcox_lambda_val = None
    
    # Yeo-Johnson dönüşümü
    try:
        yeojohnson_transformed, yeojohnson_lambda = stats.yeojohnson(session_values)
        transformations['Yeo-Johnson'] = yeojohnson_transformed
        yeojohnson_lambda_val = yeojohnson_lambda
    except:
        yeojohnson_lambda_val = None
    
    print("📊 DÖNÜŞÜM KARŞILAŞTIRMASI:")
    print(f"{'Dönüşüm':<15} {'Çarpıklık':<12} {'Kurtosis':<12} {'Normallik (p)':<15}")
    print("-" * 60)
    
    for name, data in transformations.items():
        if data is not None:
            skewness = stats.skew(data)
            kurt = stats.kurtosis(data)
            
            # Normallik testi (küçük sample)
            sample_size = min(5000, len(data))
            np.random.seed(42)
            sample_indices = np.random.choice(len(data), sample_size, replace=False)
            sample_data = data.iloc[sample_indices] if hasattr(data, 'iloc') else data[sample_indices]
            _, p_value = stats.shapiro(sample_data)
            
            print(f"{name:<15} {skewness:<12.3f} {kurt:<12.3f} {p_value:<15.2e}")
    
    if boxcox_lambda_val is not None:
        print(f"\n🔧 Box-Cox Lambda: {boxcox_lambda_val:.4f}")
    if yeojohnson_lambda_val is not None:
        print(f"🔧 Yeo-Johnson Lambda: {yeojohnson_lambda_val:.4f}")
    
    # En iyi dönüşümü öner
    print(f"\n💡 ÖNERİ:")
    print("   - Log1p dönüşümü çarpıklığı azaltır")
    print("   - Square root daha az agresif bir seçenek")
    print("   - Box-Cox optimal dönüşüm parametresi sağlar")
    print("   - Model performansı için log1p dönüşümü denenebilir")

def main():
    """Ana fonksiyon"""
    print("🚀 Datathon 2025 - Session Value Detaylı Analizi")
    print("=" * 70)
    
    # Veri yükle
    train_df = load_data()
    if train_df is None:
        return
    
    # Analizleri çalıştır
    stats_results = basic_statistics(train_df)
    percentile_analysis(train_df)
    distribution_analysis(train_df)
    segment_analysis(train_df)
    transformation_analysis(train_df)
    create_visualizations(train_df)
    
    # Özet
    print(f"\n{'='*70}")
    print("📋 SESSION VALUE ANALİZ ÖZETİ")
    print(f"{'='*70}")
    print(f"✅ Temel istatistikler hesaplandı")
    print(f"✅ Percentile analizi tamamlandı")
    print(f"✅ Dağılım testleri yapıldı")
    print(f"✅ Segmentasyon analizi gerçekleştirildi")
    print(f"✅ Dönüşüm analizleri tamamlandı")
    print(f"✅ Görselleştirmeler oluşturuldu")
    
    print(f"\n🎯 ANA BULGULAR:")
    print(f"   - Ortalama session value: {stats_results['mean']:.2f}")
    print(f"   - Medyan değer: {stats_results['median']:.2f}")
    print(f"   - Dağılım çarpık (skewness: {stats_results['skewness']:.2f})")
    print(f"   - Log dönüşümü normalizasyon için uygun")
    
    print(f"\n🏁 Session value analizi tamamlandı!")
    print(f"📝 Sonraki adım: Event türleri analizi")

if __name__ == "__main__":
    main()
