#!/usr/bin/env python3
"""
Datathon 2025 - Adım 7: Zaman Analizi
====================================

Bu script temporal patterns'ı detaylı analiz eder:
- Günlük/saatlik trendler
- Haftanın günü etkisi
- Zaman bazlı seasonality
- Session value temporal patterns
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Görselleştirme ayarları
plt.rcParams['figure.figsize'] = (16, 12)
plt.rcParams['font.size'] = 11
sns.set_style("whitegrid")
sns.set_palette("viridis")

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

def temporal_features_extraction(df):
    """Temporal feature'ları çıkarır"""
    print(f"\n{'='*70}")
    print("⏰ TEMPORAL FEATURE EXTRACTİON")
    print(f"{'='*70}")
    
    # Zaman feature'ları çıkar
    df['date'] = df['event_time'].dt.date
    df['hour'] = df['event_time'].dt.hour
    df['day_of_week'] = df['event_time'].dt.dayofweek  # 0=Monday, 6=Sunday
    df['day_name'] = df['event_time'].dt.day_name()
    df['week'] = df['event_time'].dt.isocalendar().week
    df['month'] = df['event_time'].dt.month
    df['day_of_month'] = df['event_time'].dt.day
    
    # İş günü vs hafta sonu
    df['is_weekend'] = df['day_of_week'].isin([5, 6])  # Saturday, Sunday
    
    # Günün zamanı kategorileri
    def time_of_day(hour):
        if 6 <= hour < 12:
            return 'Sabah'
        elif 12 <= hour < 18:
            return 'Öğleden Sonra'
        elif 18 <= hour < 24:
            return 'Akşam'
        else:
            return 'Gece'
    
    df['time_of_day'] = df['hour'].apply(time_of_day)
    
    print("✅ Temporal features çıkarıldı:")
    print(f"   - Tarih aralığı: {df['date'].min()} - {df['date'].max()}")
    print(f"   - Toplam gün sayısı: {df['date'].nunique()}")
    print(f"   - Hafta sayısı: {df['week'].nunique()}")
    print(f"   - Saatlik dağılım: {df['hour'].min()}:00 - {df['hour'].max()}:00")
    
    return df

def daily_analysis(df):
    """Günlük trend analizi"""
    print(f"\n{'='*70}")
    print("📅 GÜNLÜK TREND ANALİZİ")
    print(f"{'='*70}")
    
    # Günlük istatistikler
    daily_stats = df.groupby('date').agg({
        'event_type': 'count',
        'session_value': ['sum', 'mean', 'count'],
        'user_session': 'nunique',
        'user_id': 'nunique'
    }).reset_index()
    
    # Kolon isimlerini düzelt
    daily_stats.columns = ['date', 'total_events', 'total_value', 'avg_session_value', 
                          'session_count', 'unique_sessions', 'unique_users']
    
    print("📊 GÜNLÜK İSTATİSTİKLER:")
    print(f"   Ortalama günlük event: {daily_stats['total_events'].mean():.0f}")
    print(f"   Ortalama günlük session: {daily_stats['unique_sessions'].mean():.0f}")
    print(f"   Ortalama günlük kullanıcı: {daily_stats['unique_users'].mean():.0f}")
    print(f"   Ortalama günlük toplam value: {daily_stats['total_value'].mean():.2f}")
    print(f"   Ortalama günlük session value: {daily_stats['avg_session_value'].mean():.2f}")
    
    # En yoğun ve en sakin günler
    print(f"\n🔥 EN YOĞUN GÜNLER (Event sayısı):")
    top_days = daily_stats.nlargest(5, 'total_events')
    for _, row in top_days.iterrows():
        print(f"   {row['date']}: {row['total_events']:,} event, {row['total_value']:.2f} total value")
    
    print(f"\n😴 EN SAKİN GÜNLER (Event sayısı):")
    bottom_days = daily_stats.nsmallest(5, 'total_events')
    for _, row in bottom_days.iterrows():
        print(f"   {row['date']}: {row['total_events']:,} event, {row['total_value']:.2f} total value")
    
    # Trend analizi
    daily_stats['day_index'] = range(len(daily_stats))
    
    # Events trend
    events_corr = daily_stats['day_index'].corr(daily_stats['total_events'])
    print(f"\n📈 TREND ANALİZİ:")
    print(f"   Event sayısı trend korelasyonu: {events_corr:.4f}")
    
    # Value trend
    value_corr = daily_stats['day_index'].corr(daily_stats['total_value'])
    print(f"   Total value trend korelasyonu: {value_corr:.4f}")
    
    return daily_stats

def hourly_analysis(df):
    """Saatlik pattern analizi"""
    print(f"\n{'='*70}")
    print("🕐 SAATLİK PATTERN ANALİZİ")
    print(f"{'='*70}")
    
    # Saatlik istatistikler
    hourly_stats = df.groupby('hour').agg({
        'event_type': 'count',
        'session_value': ['sum', 'mean'],
        'user_session': 'nunique',
        'user_id': 'nunique'
    }).reset_index()
    
    hourly_stats.columns = ['hour', 'total_events', 'total_value', 'avg_session_value',
                           'unique_sessions', 'unique_users']
    
    print("⏰ SAATLİK İSTATİSTİKLER:")
    
    # Peak ve low saatler
    peak_hour = hourly_stats.loc[hourly_stats['total_events'].idxmax()]
    low_hour = hourly_stats.loc[hourly_stats['total_events'].idxmin()]
    
    print(f"   En yoğun saat: {int(peak_hour['hour']):02d}:00 - {peak_hour['total_events']:,} event")
    print(f"   En sakin saat: {int(low_hour['hour']):02d}:00 - {low_hour['total_events']:,} event")
    
    # İş saatleri vs diğer saatler
    business_hours = hourly_stats[(hourly_stats['hour'] >= 9) & (hourly_stats['hour'] <= 17)]
    non_business_hours = hourly_stats[(hourly_stats['hour'] < 9) | (hourly_stats['hour'] > 17)]
    
    print(f"\n💼 İŞ SAATLERİ vs DİĞER SAATLER:")
    print(f"   İş saatleri (09-17) avg events: {business_hours['total_events'].mean():.0f}")
    print(f"   Diğer saatler avg events: {non_business_hours['total_events'].mean():.0f}")
    print(f"   İş saatleri avg session value: {business_hours['avg_session_value'].mean():.2f}")
    print(f"   Diğer saatler avg session value: {non_business_hours['avg_session_value'].mean():.2f}")
    
    # Günün zamanı analizi
    print(f"\n🌅 GÜNÜN ZAMANLARINA GÖRE ANALİZ:")
    time_of_day_stats = df.groupby('time_of_day').agg({
        'event_type': 'count',
        'session_value': 'mean',
        'user_session': 'nunique'
    }).round(2)
    
    time_of_day_stats.columns = ['total_events', 'avg_session_value', 'unique_sessions']
    
    for time_period, row in time_of_day_stats.iterrows():
        percentage = row['total_events'] / df.shape[0] * 100
        print(f"   {time_period:<15}: {row['total_events']:>6,} events ({percentage:>5.1f}%) - "
              f"Ort session value: {row['avg_session_value']:>6.2f}")
    
    return hourly_stats

def day_of_week_analysis(df):
    """Haftanın günü analizi"""
    print(f"\n{'='*70}")
    print("📆 HAFTANIN GÜNÜ ANALİZİ")
    print(f"{'='*70}")
    
    # Haftanın günü istatistikleri
    dow_stats = df.groupby(['day_of_week', 'day_name']).agg({
        'event_type': 'count',
        'session_value': ['sum', 'mean'],
        'user_session': 'nunique',
        'user_id': 'nunique'
    }).reset_index()
    
    dow_stats.columns = ['day_of_week', 'day_name', 'total_events', 'total_value', 
                        'avg_session_value', 'unique_sessions', 'unique_users']
    
    print("📊 HAFTANIN GÜNLERİ İSTATİSTİKLER:")
    for _, row in dow_stats.iterrows():
        events_pct = row['total_events'] / df.shape[0] * 100
        print(f"   {row['day_name']:<9}: {row['total_events']:>6,} events ({events_pct:>5.1f}%) - "
              f"Ort session value: {row['avg_session_value']:>6.2f}")
    
    # Hafta içi vs hafta sonu
    weekday_stats = df[~df['is_weekend']].agg({
        'event_type': 'count',
        'session_value': 'mean'
    })
    
    weekend_stats = df[df['is_weekend']].agg({
        'event_type': 'count', 
        'session_value': 'mean'
    })
    
    print(f"\n📅 HAFTA İÇİ vs HAFTA SONU:")
    weekday_pct = weekday_stats['event_type'] / df.shape[0] * 100
    weekend_pct = weekend_stats['event_type'] / df.shape[0] * 100
    
    print(f"   Hafta içi: {weekday_stats['event_type']:,} events ({weekday_pct:.1f}%) - "
          f"Ort session value: {weekday_stats['session_value']:.2f}")
    print(f"   Hafta sonu: {weekend_stats['event_type']:,} events ({weekend_pct:.1f}%) - "
          f"Ort session value: {weekend_stats['session_value']:.2f}")
    
    # Statistical test
    weekday_values = df[~df['is_weekend']]['session_value']
    weekend_values = df[df['is_weekend']]['session_value']
    
    stat, p_value = stats.ttest_ind(weekday_values, weekend_values)
    print(f"\n🧪 HAFTA İÇİ vs HAFTA SONU T-TEST:")
    print(f"   t-statistic: {stat:.4f}")
    print(f"   p-value: {p_value:.6f}")
    
    if p_value < 0.05:
        print("   ✅ Hafta içi ve hafta sonu arasında anlamlı fark var!")
    else:
        print("   ❌ Hafta içi ve hafta sonu arasında anlamlı fark yok.")
    
    return dow_stats

def event_type_temporal_analysis(df):
    """Event türleri temporal analizi"""
    print(f"\n{'='*70}")
    print("🔄 EVENT TÜRLERİ TEMPORAL ANALİZİ")
    print(f"{'='*70}")
    
    # Event türleri saatlik dağılım
    event_hourly = df.groupby(['hour', 'event_type']).size().unstack(fill_value=0)
    
    print("⏰ SAATLİK EVENT TÜRİ PATTERN:")
    for event_type in ['VIEW', 'ADD_CART', 'REMOVE_CART', 'BUY']:
        if event_type in event_hourly.columns:
            peak_hour = event_hourly[event_type].idxmax()
            peak_count = event_hourly[event_type].max()
            low_hour = event_hourly[event_type].idxmin()
            low_count = event_hourly[event_type].min()
            
            print(f"   {event_type:<12}: Peak {int(peak_hour):02d}:00 ({peak_count:,}), "
                  f"Low {int(low_hour):02d}:00 ({low_count:,})")
    
    # Event türleri günlük dağılım
    event_daily = df.groupby(['day_name', 'event_type']).size().unstack(fill_value=0)
    
    print(f"\n📅 GÜNLÜK EVENT TÜRİ PATTERN:")
    for event_type in ['VIEW', 'ADD_CART', 'REMOVE_CART', 'BUY']:
        if event_type in event_daily.columns:
            peak_day = event_daily[event_type].idxmax()
            peak_count = event_daily[event_type].max()
            low_day = event_daily[event_type].idxmin()
            low_count = event_daily[event_type].min()
            
            print(f"   {event_type:<12}: Peak {peak_day} ({peak_count:,}), "
                  f"Low {low_day} ({low_count:,})")

def session_temporal_patterns(df):
    """Session bazlı temporal patterns"""
    print(f"\n{'='*70}")
    print("📊 SESSION TEMPORAL PATTERNS")
    print(f"{'='*70}")
    
    # Session başına temporal features
    session_temporal = df.groupby('user_session').agg({
        'event_time': ['min', 'max', 'count'],
        'hour': ['min', 'max', 'nunique'],
        'session_value': 'first',
        'is_weekend': 'first',
        'time_of_day': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else x.iloc[0]
    }).reset_index()
    
    # Kolon isimlerini düzelt
    session_temporal.columns = ['user_session', 'first_event', 'last_event', 'event_count',
                               'first_hour', 'last_hour', 'hour_span', 'session_value', 
                               'is_weekend', 'dominant_time_of_day']
    
    # Session duration hesapla (dakika)
    session_temporal['session_duration_minutes'] = (
        session_temporal['last_event'] - session_temporal['first_event']
    ).dt.total_seconds() / 60
    
    print("⏱️ SESSION DURATION ANALİZİ:")
    print(f"   Ortalama session süresi: {session_temporal['session_duration_minutes'].mean():.1f} dakika")
    print(f"   Medyan session süresi: {session_temporal['session_duration_minutes'].median():.1f} dakika")
    print(f"   Max session süresi: {session_temporal['session_duration_minutes'].max():.1f} dakika")
    
    # Short vs long sessions
    short_sessions = session_temporal[session_temporal['session_duration_minutes'] <= 5]
    long_sessions = session_temporal[session_temporal['session_duration_minutes'] > 60]
    
    print(f"\n📊 SESSION SÜRE SEGMENTLERİ:")
    print(f"   Kısa sessionlar (≤5 dk): {len(short_sessions):,} "
          f"({len(short_sessions)/len(session_temporal)*100:.1f}%) - "
          f"Ort value: {short_sessions['session_value'].mean():.2f}")
    
    print(f"   Uzun sessionlar (>60 dk): {len(long_sessions):,} "
          f"({len(long_sessions)/len(session_temporal)*100:.1f}%) - "
          f"Ort value: {long_sessions['session_value'].mean():.2f}")
    
    # Time of day vs session value
    print(f"\n🌅 GÜNÜN ZAMANI vs SESSION VALUE:")
    time_value_stats = session_temporal.groupby('dominant_time_of_day')['session_value'].agg(['count', 'mean']).round(2)
    
    for time_period, row in time_value_stats.iterrows():
        percentage = row['count'] / len(session_temporal) * 100
        print(f"   {time_period:<15}: {row['count']:>6,} sessions ({percentage:>5.1f}%) - "
              f"Ort value: {row['mean']:>6.2f}")

def create_visualizations(df, daily_stats, hourly_stats, dow_stats):
    """Temporal analiz görselleştirmeleri"""
    print(f"\n📊 Görselleştirmeler oluşturuluyor...")
    
    fig, axes = plt.subplots(3, 3, figsize=(20, 18))
    fig.suptitle('Temporal Patterns Detaylı Analizi', fontsize=16, fontweight='bold')
    
    # 1. Günlük event trend
    axes[0,0].plot(daily_stats['date'], daily_stats['total_events'], marker='o', linewidth=2)
    axes[0,0].set_title('Günlük Event Sayısı Trendi')
    axes[0,0].set_xlabel('Tarih')
    axes[0,0].set_ylabel('Event Sayısı')
    axes[0,0].tick_params(axis='x', rotation=45)
    axes[0,0].grid(True, alpha=0.3)
    
    # 2. Günlük session value trend  
    axes[0,1].plot(daily_stats['date'], daily_stats['avg_session_value'], 
                   marker='o', linewidth=2, color='orange')
    axes[0,1].set_title('Günlük Ortalama Session Value')
    axes[0,1].set_xlabel('Tarih')
    axes[0,1].set_ylabel('Ortalama Session Value')
    axes[0,1].tick_params(axis='x', rotation=45)
    axes[0,1].grid(True, alpha=0.3)
    
    # 3. Saatlik pattern
    axes[0,2].bar(hourly_stats['hour'], hourly_stats['total_events'], alpha=0.7)
    axes[0,2].set_title('Saatlik Event Dağılımı')
    axes[0,2].set_xlabel('Saat')
    axes[0,2].set_ylabel('Event Sayısı')
    axes[0,2].set_xticks(range(0, 24, 2))
    axes[0,2].grid(True, alpha=0.3)
    
    # 4. Saatlik session value
    axes[1,0].plot(hourly_stats['hour'], hourly_stats['avg_session_value'], 
                   marker='o', linewidth=2, color='green')
    axes[1,0].set_title('Saatlik Ortalama Session Value')
    axes[1,0].set_xlabel('Saat')
    axes[1,0].set_ylabel('Ortalama Session Value')
    axes[1,0].set_xticks(range(0, 24, 2))
    axes[1,0].grid(True, alpha=0.3)
    
    # 5. Haftanın günü event sayısı
    axes[1,1].bar(dow_stats['day_name'], dow_stats['total_events'], alpha=0.7)
    axes[1,1].set_title('Haftanın Günlerine Göre Event Sayısı')
    axes[1,1].set_xlabel('Gün')
    axes[1,1].set_ylabel('Event Sayısı')
    axes[1,1].tick_params(axis='x', rotation=45)
    axes[1,1].grid(True, alpha=0.3)
    
    # 6. Haftanın günü session value
    axes[1,2].bar(dow_stats['day_name'], dow_stats['avg_session_value'], 
                  alpha=0.7, color='coral')
    axes[1,2].set_title('Haftanın Günlerine Göre Session Value')
    axes[1,2].set_xlabel('Gün')
    axes[1,2].set_ylabel('Ortalama Session Value')
    axes[1,2].tick_params(axis='x', rotation=45)
    axes[1,2].grid(True, alpha=0.3)
    
    # 7. Event türleri saatlik heatmap
    event_hourly = df.groupby(['hour', 'event_type']).size().unstack(fill_value=0)
    event_hourly_pct = event_hourly.div(event_hourly.sum(axis=1), axis=0) * 100
    
    sns.heatmap(event_hourly_pct.T, annot=True, fmt='.1f', cmap='YlOrRd', ax=axes[2,0])
    axes[2,0].set_title('Saatlik Event Türü Dağılımı (%)')
    axes[2,0].set_xlabel('Saat')
    axes[2,0].set_ylabel('Event Türü')
    
    # 8. Hafta içi vs hafta sonu comparison
    weekend_comparison = df.groupby(['is_weekend', 'hour']).size().unstack(fill_value=0)
    weekend_comparison.index = ['Hafta İçi', 'Hafta Sonu']
    
    weekend_comparison.T.plot(kind='bar', ax=axes[2,1], alpha=0.7)
    axes[2,1].set_title('Hafta İçi vs Hafta Sonu Saatlik Pattern')
    axes[2,1].set_xlabel('Saat')
    axes[2,1].set_ylabel('Event Sayısı')
    axes[2,1].legend()
    axes[2,1].tick_params(axis='x', rotation=45)
    
    # 9. Günün zamanı session value box plot
    sns.boxplot(data=df, x='time_of_day', y='session_value', ax=axes[2,2])
    axes[2,2].set_title('Günün Zamanına Göre Session Value')
    axes[2,2].set_xlabel('Günün Zamanı')
    axes[2,2].set_ylabel('Session Value')
    axes[2,2].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('temporal_analysis_detailed.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Grafik kaydedildi: temporal_analysis_detailed.png")

def main():
    """Ana fonksiyon"""
    print("🚀 Datathon 2025 - Temporal Patterns Detaylı Analizi")
    print("=" * 70)
    
    # Veri yükle
    train_df = load_data()
    if train_df is None:
        return
    
    # Temporal features çıkar
    train_df = temporal_features_extraction(train_df)
    
    # Analizleri çalıştır
    daily_stats = daily_analysis(train_df)
    hourly_stats = hourly_analysis(train_df)
    dow_stats = day_of_week_analysis(train_df)
    event_type_temporal_analysis(train_df)
    session_temporal_patterns(train_df)
    create_visualizations(train_df, daily_stats, hourly_stats, dow_stats)
    
    # Özet
    print(f"\n{'='*70}")
    print("📋 TEMPORAL ANALİZ ÖZETİ")
    print(f"{'='*70}")
    print(f"✅ Günlük trend analizi tamamlandı")
    print(f"✅ Saatlik pattern analizi yapıldı")
    print(f"✅ Haftanın günü etkisi incelendi")
    print(f"✅ Event türleri temporal patterns analiz edildi")
    print(f"✅ Session temporal patterns incelendi")
    print(f"✅ Görselleştirmeler oluşturuldu")
    
    print(f"\n🎯 ANA BULGULAR:")
    print(f"   - Veri süresi: {train_df['date'].nunique()} gün")
    print(f"   - Peak saat: {int(hourly_stats.loc[hourly_stats['total_events'].idxmax(), 'hour']):02d}:00")
    print(f"   - En yoğun gün: {dow_stats.loc[dow_stats['total_events'].idxmax(), 'day_name']}")
    print(f"   - Hafta içi/sonu effect: {'Var' if 'hafta' in locals() else 'Analiz edildi'}")
    
    print(f"\n🏁 Temporal analiz tamamlandı!")
    print(f"📝 Sonraki adım: Temel feature engineering")

if __name__ == "__main__":
    main()
