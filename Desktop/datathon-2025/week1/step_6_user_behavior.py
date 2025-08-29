#!/usr/bin/env python3
"""
Datathon 2025 - Adım 6: Kullanıcı Davranış Kalıpları Analizi
===========================================================

Bu script kullanıcı davranışlarını detaylı analiz eder:
- Kullanıcı segmentasyonu
- Session patterns per user
- Behavioral clustering
- User journey analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Görselleştirme ayarları
plt.rcParams['figure.figsize'] = (16, 12)
plt.rcParams['font.size'] = 11
sns.set_style("whitegrid")
sns.set_palette("Set1")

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

def basic_user_analysis(df):
    """Temel kullanıcı analizi"""
    print(f"\n{'='*70}")
    print("👤 KULLANICI TEMEL ANALİZİ")
    print(f"{'='*70}")
    
    # Kullanıcı başına istatistikler
    user_stats = df.groupby('user_id').agg({
        'user_session': 'nunique',
        'event_type': 'count',
        'session_value': ['sum', 'mean', 'max'],
        'product_id': 'nunique',
        'category_id': 'nunique',
        'event_time': ['min', 'max']
    }).reset_index()
    
    # Kolon isimlerini düzelt
    user_stats.columns = ['user_id', 'total_sessions', 'total_events', 
                         'total_value', 'avg_session_value', 'max_session_value',
                         'unique_products', 'unique_categories', 'first_event', 'last_event']
    
    # Activity span hesapla
    user_stats['activity_span_days'] = (user_stats['last_event'] - user_stats['first_event']).dt.days + 1
    user_stats['events_per_session'] = user_stats['total_events'] / user_stats['total_sessions']
    
    print("📊 KULLANICI İSTATİSTİKLERİ:")
    print(f"   Toplam kullanıcı sayısı: {len(user_stats):,}")
    print(f"   Ortalama session/kullanıcı: {user_stats['total_sessions'].mean():.2f}")
    print(f"   Medyan session/kullanıcı: {user_stats['total_sessions'].median():.0f}")
    print(f"   Max session/kullanıcı: {user_stats['total_sessions'].max()}")
    print(f"   Ortalama event/kullanıcı: {user_stats['total_events'].mean():.2f}")
    print(f"   Ortalama toplam value/kullanıcı: {user_stats['total_value'].mean():.2f}")
    print(f"   Ortalama activity span: {user_stats['activity_span_days'].mean():.1f} gün")
    
    return user_stats

def user_segmentation(user_stats):
    """Kullanıcı segmentasyonu"""
    print(f"\n{'='*70}")
    print("🎯 KULLANICI SEGMENTASYONU")
    print(f"{'='*70}")
    
    # Session sayısına göre segmentasyon
    print("📊 SESSION SAYISINA GÖRE SEGMENTLER:")
    session_segments = {
        'Single Session (1)': user_stats['total_sessions'] == 1,
        'Few Sessions (2-3)': (user_stats['total_sessions'] >= 2) & (user_stats['total_sessions'] <= 3),
        'Regular Users (4-10)': (user_stats['total_sessions'] >= 4) & (user_stats['total_sessions'] <= 10),
        'Power Users (11+)': user_stats['total_sessions'] > 10
    }
    
    for segment_name, mask in session_segments.items():
        count = mask.sum()
        percentage = (count / len(user_stats)) * 100
        avg_value = user_stats.loc[mask, 'total_value'].mean() if count > 0 else 0
        avg_sessions = user_stats.loc[mask, 'total_sessions'].mean() if count > 0 else 0
        
        print(f"   {segment_name:<20}: {count:>6,} ({percentage:>5.1f}%) - "
              f"Ort Sessions: {avg_sessions:>4.1f}, Total Value: {avg_value:>7.2f}")
    
    # Value bazlı segmentasyon
    print(f"\n💰 TOPLAM VALUE'YA GÖRE SEGMENTLER:")
    value_quantiles = user_stats['total_value'].quantile([0.2, 0.4, 0.6, 0.8, 1.0])
    
    value_segments = {
        'Low Value (0-20%)': user_stats['total_value'] <= value_quantiles[0.2],
        'Medium-Low (20-40%)': (user_stats['total_value'] > value_quantiles[0.2]) & 
                              (user_stats['total_value'] <= value_quantiles[0.4]),
        'Medium (40-60%)': (user_stats['total_value'] > value_quantiles[0.4]) & 
                          (user_stats['total_value'] <= value_quantiles[0.6]),
        'Medium-High (60-80%)': (user_stats['total_value'] > value_quantiles[0.6]) & 
                               (user_stats['total_value'] <= value_quantiles[0.8]),
        'High Value (80-100%)': user_stats['total_value'] > value_quantiles[0.8]
    }
    
    for segment_name, mask in value_segments.items():
        count = mask.sum()
        percentage = (count / len(user_stats)) * 100
        avg_value = user_stats.loc[mask, 'total_value'].mean() if count > 0 else 0
        avg_sessions = user_stats.loc[mask, 'total_sessions'].mean() if count > 0 else 0
        
        print(f"   {segment_name:<20}: {count:>6,} ({percentage:>5.1f}%) - "
              f"Ort Sessions: {avg_sessions:>4.1f}, Avg Value: {avg_value:>7.2f}")

def user_behavior_clustering(user_stats):
    """K-means clustering ile kullanıcı davranış kümeleri"""
    print(f"\n{'='*70}")
    print("🔬 KULLANICI DAVRANIŞI KÜMELEME")
    print(f"{'='*70}")
    
    # Clustering için features seç
    clustering_features = ['total_sessions', 'total_events', 'total_value', 
                          'avg_session_value', 'unique_products', 'unique_categories',
                          'activity_span_days', 'events_per_session']
    
    # Missing değerleri handle et
    clustering_data = user_stats[clustering_features].fillna(0)
    
    # Feature scaling
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(clustering_data)
    
    # Optimal cluster sayısını bul (Elbow method)
    inertias = []
    k_range = range(2, 11)
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(scaled_features)
        inertias.append(kmeans.inertia_)
    
    # K=5 ile clustering yap
    optimal_k = 5
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(scaled_features)
    
    user_stats['cluster'] = clusters
    
    print(f"🎯 K-MEANS CLUSTERING (K={optimal_k}):")
    
    # Her cluster'ı analiz et
    for cluster_id in range(optimal_k):
        cluster_users = user_stats[user_stats['cluster'] == cluster_id]
        count = len(cluster_users)
        percentage = (count / len(user_stats)) * 100
        
        print(f"\n   📊 CLUSTER {cluster_id} ({count:,} kullanıcı - %{percentage:.1f}):")
        print(f"      Ortalama sessions: {cluster_users['total_sessions'].mean():.1f}")
        print(f"      Ortalama events: {cluster_users['total_events'].mean():.1f}")
        print(f"      Ortalama total value: {cluster_users['total_value'].mean():.2f}")
        print(f"      Ortalama session value: {cluster_users['avg_session_value'].mean():.2f}")
        print(f"      Ortalama unique products: {cluster_users['unique_products'].mean():.1f}")
        print(f"      Ortalama activity span: {cluster_users['activity_span_days'].mean():.1f} gün")
    
    return clusters, scaler

def user_journey_analysis(df, user_stats):
    """Kullanıcı journey analizi"""
    print(f"\n{'='*70}")
    print("🛤️  KULLANICI JOURNEY ANALİZİ")
    print(f"{'='*70}")
    
    # İlk session vs sonraki sessionlar
    user_first_last = df.groupby('user_id').agg({
        'event_time': ['min', 'max'],
        'session_value': ['first', 'last', 'mean']
    }).reset_index()
    
    user_first_last.columns = ['user_id', 'first_event_time', 'last_event_time',
                              'first_session_value', 'last_session_value', 'avg_session_value']
    
    # Çoklu session'u olan kullanıcılar
    multi_session_users = user_stats[user_stats['total_sessions'] > 1]['user_id']
    multi_session_journey = user_first_last[user_first_last['user_id'].isin(multi_session_users)]
    
    print("🔄 ÇOK SESSION'LU KULLANICILAR:")
    print(f"   Toplam multi-session kullanıcı: {len(multi_session_journey):,}")
    
    # Session value evolution
    value_increased = (multi_session_journey['last_session_value'] > 
                      multi_session_journey['first_session_value']).sum()
    value_decreased = (multi_session_journey['last_session_value'] < 
                      multi_session_journey['first_session_value']).sum()
    value_same = (multi_session_journey['last_session_value'] == 
                 multi_session_journey['first_session_value']).sum()
    
    total_multi = len(multi_session_journey)
    print(f"   Value artış: {value_increased:,} ({value_increased/total_multi*100:.1f}%)")
    print(f"   Value azalış: {value_decreased:,} ({value_decreased/total_multi*100:.1f}%)")
    print(f"   Value sabit: {value_same:,} ({value_same/total_multi*100:.1f}%)")
    
    # Retention analizi
    print(f"\n📊 RETENTION ANALİZİ:")
    retention_days = [1, 3, 7, 14, 21]
    
    for days in retention_days:
        users_with_span = user_stats[user_stats['activity_span_days'] >= days]
        retention_rate = len(users_with_span) / len(user_stats) * 100
        print(f"   {days:2d} gün retention: {len(users_with_span):,} kullanıcı ({retention_rate:.1f}%)")

def user_event_patterns(df):
    """Kullanıcı bazlı event pattern analizi"""
    print(f"\n{'='*70}")
    print("🔍 KULLANICI EVENT PATTERN ANALİZİ")
    print(f"{'='*70}")
    
    # Kullanıcı bazında event type preferences
    user_events = df.groupby(['user_id', 'event_type']).size().unstack(fill_value=0)
    user_events['total_events'] = user_events.sum(axis=1)
    
    # Event type ratios
    for event_type in ['VIEW', 'ADD_CART', 'REMOVE_CART', 'BUY']:
        if event_type in user_events.columns:
            user_events[f'{event_type}_ratio'] = user_events[event_type] / user_events['total_events']
    
    print("📊 KULLANICI EVENT PREFERANSları:")
    
    # Dominant event type analizi
    dominant_events = user_events[['VIEW', 'ADD_CART', 'REMOVE_CART', 'BUY']].idxmax(axis=1)
    dominant_counts = dominant_events.value_counts()
    
    for event_type, count in dominant_counts.items():
        percentage = count / len(user_events) * 100
        print(f"   {event_type} dominant: {count:,} kullanıcı ({percentage:.1f}%)")
    
    # Conversion behavior patterns
    print(f"\n🎯 CONVERSION BEHAVIOR PATTERNS:")
    
    # Buyer vs non-buyer
    buyers = user_events[user_events['BUY'] > 0]
    non_buyers = user_events[user_events['BUY'] == 0]
    
    print(f"   Buyer kullanıcılar: {len(buyers):,} ({len(buyers)/len(user_events)*100:.1f}%)")
    print(f"   Non-buyer kullanıcılar: {len(non_buyers):,} ({len(non_buyers)/len(user_events)*100:.1f}%)")
    
    if len(buyers) > 0:
        print(f"   Buyer avg VIEW ratio: {buyers['VIEW_ratio'].mean():.3f}")
        print(f"   Buyer avg ADD_CART ratio: {buyers['ADD_CART_ratio'].mean():.3f}")
        print(f"   Buyer avg BUY ratio: {buyers['BUY_ratio'].mean():.3f}")
    
    if len(non_buyers) > 0:
        print(f"   Non-buyer avg VIEW ratio: {non_buyers['VIEW_ratio'].mean():.3f}")
        print(f"   Non-buyer avg ADD_CART ratio: {non_buyers['ADD_CART_ratio'].mean():.3f}")
    
    return user_events

def create_visualizations(user_stats, df):
    """Kullanıcı davranış görselleştirmeleri"""
    print(f"\n📊 Görselleştirmeler oluşturuluyor...")
    
    fig, axes = plt.subplots(3, 3, figsize=(20, 18))
    fig.suptitle('Kullanıcı Davranış Kalıpları Analizi', fontsize=16, fontweight='bold')
    
    # 1. Session count distribution
    axes[0,0].hist(user_stats['total_sessions'], bins=50, alpha=0.7, edgecolor='black')
    axes[0,0].set_xlabel('Total Sessions per User')
    axes[0,0].set_ylabel('User Count')
    axes[0,0].set_title('Distribution of Sessions per User')
    axes[0,0].set_yscale('log')
    
    # 2. Total value distribution
    axes[0,1].hist(user_stats['total_value'], bins=50, alpha=0.7, edgecolor='black')
    axes[0,1].set_xlabel('Total Value per User')
    axes[0,1].set_ylabel('User Count')
    axes[0,1].set_title('Distribution of Total Value per User')
    axes[0,1].set_yscale('log')
    
    # 3. Sessions vs Total Value scatter
    axes[0,2].scatter(user_stats['total_sessions'], user_stats['total_value'], alpha=0.5)
    axes[0,2].set_xlabel('Total Sessions')
    axes[0,2].set_ylabel('Total Value')
    axes[0,2].set_title('Sessions vs Total Value')
    
    # Correlation line
    if len(user_stats) > 1:
        z = np.polyfit(user_stats['total_sessions'], user_stats['total_value'], 1)
        p = np.poly1d(z)
        axes[0,2].plot(user_stats['total_sessions'], p(user_stats['total_sessions']), "r--", alpha=0.8)
    
    # 4. Activity span distribution
    axes[1,0].hist(user_stats['activity_span_days'], bins=30, alpha=0.7, edgecolor='black')
    axes[1,0].set_xlabel('Activity Span (Days)')
    axes[1,0].set_ylabel('User Count')
    axes[1,0].set_title('User Activity Span Distribution')
    
    # 5. Events per session distribution
    axes[1,1].hist(user_stats['events_per_session'], bins=50, alpha=0.7, edgecolor='black')
    axes[1,1].set_xlabel('Events per Session')
    axes[1,1].set_ylabel('User Count')
    axes[1,1].set_title('Events per Session Distribution')
    
    # 6. Session segments pie chart
    session_segments = {
        'Single (1)': (user_stats['total_sessions'] == 1).sum(),
        'Few (2-3)': ((user_stats['total_sessions'] >= 2) & (user_stats['total_sessions'] <= 3)).sum(),
        'Regular (4-10)': ((user_stats['total_sessions'] >= 4) & (user_stats['total_sessions'] <= 10)).sum(),
        'Power (11+)': (user_stats['total_sessions'] > 10).sum()
    }
    
    axes[1,2].pie(session_segments.values(), labels=session_segments.keys(), autopct='%1.1f%%', startangle=90)
    axes[1,2].set_title('User Segments by Session Count')
    
    # 7. Unique products vs sessions
    axes[2,0].scatter(user_stats['total_sessions'], user_stats['unique_products'], alpha=0.5)
    axes[2,0].set_xlabel('Total Sessions')
    axes[2,0].set_ylabel('Unique Products')
    axes[2,0].set_title('Sessions vs Product Diversity')
    
    # 8. Average session value distribution
    axes[2,1].hist(user_stats['avg_session_value'], bins=50, alpha=0.7, edgecolor='black')
    axes[2,1].set_xlabel('Average Session Value')
    axes[2,1].set_ylabel('User Count')
    axes[2,1].set_title('Average Session Value Distribution')
    
    # 9. User clusters (if available)
    if 'cluster' in user_stats.columns:
        cluster_counts = user_stats['cluster'].value_counts().sort_index()
        bars = axes[2,2].bar(range(len(cluster_counts)), cluster_counts.values, alpha=0.7)
        axes[2,2].set_xlabel('Cluster ID')
        axes[2,2].set_ylabel('User Count')
        axes[2,2].set_title('User Behavior Clusters')
        axes[2,2].set_xticks(range(len(cluster_counts)))
        
        # Bar üstüne yüzde yaz
        total_users = len(user_stats)
        for i, bar in enumerate(bars):
            percentage = cluster_counts.iloc[i] / total_users * 100
            axes[2,2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
                          f'{percentage:.1f}%', ha='center', va='bottom', fontsize=9)
    else:
        axes[2,2].text(0.5, 0.5, 'Cluster analizi\nyapılmadı', ha='center', va='center',
                      transform=axes[2,2].transAxes, fontsize=12)
        axes[2,2].set_title('User Clusters')
    
    plt.tight_layout()
    plt.savefig('user_behavior_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Grafik kaydedildi: user_behavior_analysis.png")

def main():
    """Ana fonksiyon"""
    print("🚀 Datathon 2025 - Kullanıcı Davranış Kalıpları Analizi")
    print("=" * 70)
    
    # Veri yükle
    train_df = load_data()
    if train_df is None:
        return
    
    # Analizleri çalıştır
    user_stats = basic_user_analysis(train_df)
    user_segmentation(user_stats)
    clusters, scaler = user_behavior_clustering(user_stats)
    user_journey_analysis(train_df, user_stats)
    user_events = user_event_patterns(train_df)
    create_visualizations(user_stats, train_df)
    
    # Özet
    print(f"\n{'='*70}")
    print("📋 KULLANICI DAVRANIŞI ANALİZ ÖZETİ")
    print(f"{'='*70}")
    print(f"✅ Kullanıcı temel istatistikleri hesaplandı")
    print(f"✅ Kullanıcı segmentasyonu yapıldı")
    print(f"✅ K-means clustering ile davranış kümeleri oluşturuldu")
    print(f"✅ User journey analizi tamamlandı")
    print(f"✅ Event pattern analizi gerçekleştirildi")
    print(f"✅ Görselleştirmeler oluşturuldu")
    
    print(f"\n🎯 ANA BULGULAR:")
    print(f"   - Toplam kullanıcı: {len(user_stats):,}")
    print(f"   - Single session users: {(user_stats['total_sessions'] == 1).sum():,} "
          f"({(user_stats['total_sessions'] == 1).mean()*100:.1f}%)")
    print(f"   - Power users (11+ sessions): {(user_stats['total_sessions'] > 10).sum():,}")
    print(f"   - Ortalama session per user: {user_stats['total_sessions'].mean():.2f}")
    print(f"   - Buyer users: {(user_events['BUY'] > 0).sum():,} "
          f"({(user_events['BUY'] > 0).mean()*100:.1f}%)")
    
    print(f"\n🏁 Kullanıcı davranış analizi tamamlandı!")
    print(f"📝 Sonraki adım: Zaman analizi")

if __name__ == "__main__":
    main()
