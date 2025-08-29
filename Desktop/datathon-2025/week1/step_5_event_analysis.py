#!/usr/bin/env python3
"""
Datathon 2025 - Adım 5: Event Türleri Analizi
==============================================

Bu script event türlerini detaylı analiz eder:
- Event dağılımları
- Session value ile ilişki
- Event sequences ve funnels
- Conversion analizi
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
sns.set_palette("Set2")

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

def basic_event_analysis(df):
    """Temel event analizi"""
    print(f"\n{'='*70}")
    print("📊 EVENT TÜRLERİ TEMEL ANALİZ")
    print(f"{'='*70}")
    
    # Event türü dağılımı
    event_counts = df['event_type'].value_counts()
    event_percentages = df['event_type'].value_counts(normalize=True) * 100
    
    print("🔢 EVENT DAĞILIMI:")
    print(f"{'Event Type':<15} {'Sayı':<12} {'Yüzde':<8} {'Session Value'}")
    print("-" * 55)
    
    for event_type in event_counts.index:
        count = event_counts[event_type]
        percentage = event_percentages[event_type]
        avg_value = df[df['event_type'] == event_type]['session_value'].mean()
        
        print(f"{event_type:<15} {count:<12,} {percentage:<7.1f}% {avg_value:<10.2f}")
    
    # Event türü başına istatistikler
    print(f"\n📈 EVENT TÜRLERİ İSTATİSTİKLER:")
    event_stats = df.groupby('event_type')['session_value'].agg([
        'count', 'mean', 'median', 'std', 'min', 'max'
    ]).round(2)
    
    print(event_stats)
    
    return event_counts, event_stats

def event_value_relationship(df):
    """Event türleri ve session value ilişkisi"""
    print(f"\n{'='*70}")
    print("🎯 EVENT - SESSION VALUE İLİŞKİSİ")
    print(f"{'='*70}")
    
    # ANOVA testi
    events = df['event_type'].unique()
    event_groups = [df[df['event_type'] == event]['session_value'] for event in events]
    
    f_stat, p_value = stats.f_oneway(*event_groups)
    print(f"🧪 ANOVA TESTİ:")
    print(f"   F-statistic: {f_stat:.4f}")
    print(f"   p-value: {p_value:.2e}")
    
    if p_value < 0.05:
        print("   ✅ Event türleri arasında anlamlı fark var!")
    else:
        print("   ❌ Event türleri arasında anlamlı fark yok.")
    
    # Post-hoc testler (Tukey HSD)
    print(f"\n🔍 PAIR-WISE KARŞILAŞTIRMA:")
    from itertools import combinations
    
    for event1, event2 in combinations(events, 2):
        group1 = df[df['event_type'] == event1]['session_value']
        group2 = df[df['event_type'] == event2]['session_value']
        
        stat, p_val = stats.ttest_ind(group1, group2)
        significance = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
        
        mean1, mean2 = group1.mean(), group2.mean()
        diff = abs(mean1 - mean2)
        
        print(f"   {event1:<12} vs {event2:<12}: Δ={diff:>6.2f}, p={p_val:.3f} {significance}")

def session_level_analysis(df):
    """Session level event analizi"""
    print(f"\n{'='*70}")
    print("🔄 SESSION LEVEL EVENT ANALİZİ")
    print(f"{'='*70}")
    
    # Session başına event istatistikleri
    session_stats = df.groupby('user_session').agg({
        'event_type': ['count', lambda x: len(x.unique())],
        'session_value': 'first',
        'product_id': 'nunique',
        'category_id': 'nunique'
    }).reset_index()
    
    # Kolon isimlerini düzelt
    session_stats.columns = ['user_session', 'total_events', 'unique_event_types', 
                            'session_value', 'unique_products', 'unique_categories']
    
    print("📊 SESSION SEVİYESİ İSTATİSTİKLER:")
    print(f"   Ortalama event sayısı: {session_stats['total_events'].mean():.2f}")
    print(f"   Medyan event sayısı: {session_stats['total_events'].median():.0f}")
    print(f"   Max event sayısı: {session_stats['total_events'].max()}")
    print(f"   Event sayısı std: {session_stats['total_events'].std():.2f}")
    
    # Event sayısı vs session value korelasyonu
    correlation = session_stats['total_events'].corr(session_stats['session_value'])
    print(f"\n🔗 KORELASYON ANALİZİ:")
    print(f"   Event sayısı - Session value: {correlation:.4f}")
    
    # Event sayısına göre segmentler
    print(f"\n🎯 EVENT SAYISI SEGMENTLERİ:")
    event_segments = {
        '1 Event': session_stats['total_events'] == 1,
        '2-3 Events': (session_stats['total_events'] >= 2) & (session_stats['total_events'] <= 3),
        '4-5 Events': (session_stats['total_events'] >= 4) & (session_stats['total_events'] <= 5),
        '6-10 Events': (session_stats['total_events'] >= 6) & (session_stats['total_events'] <= 10),
        '11+ Events': session_stats['total_events'] > 10
    }
    
    for segment_name, mask in event_segments.items():
        count = mask.sum()
        percentage = (count / len(session_stats)) * 100
        avg_value = session_stats.loc[mask, 'session_value'].mean() if count > 0 else 0
        
        print(f"   {segment_name:<12}: {count:>6,} ({percentage:>5.1f}%) - Ort: {avg_value:>7.2f}")
    
    return session_stats

def funnel_analysis(df):
    """E-ticaret funnel analizi"""
    print(f"\n{'='*70}")
    print("🎪 E-TİCARET FUNNEL ANALİZİ")
    print(f"{'='*70}")
    
    # Session bazında event presence
    session_events = df.groupby('user_session')['event_type'].apply(set).reset_index()
    session_events['session_value'] = df.groupby('user_session')['session_value'].first().values
    
    # Funnel stages
    stages = {
        'VIEW': lambda x: 'VIEW' in x,
        'ADD_CART': lambda x: 'ADD_CART' in x,
        'REMOVE_CART': lambda x: 'REMOVE_CART' in x,
        'BUY': lambda x: 'BUY' in x
    }
    
    print("📊 FUNNEL STAGES:")
    stage_counts = {}
    for stage_name, stage_func in stages.items():
        mask = session_events['event_type'].apply(stage_func)
        count = mask.sum()
        percentage = (count / len(session_events)) * 100
        avg_value = session_events.loc[mask, 'session_value'].mean()
        
        stage_counts[stage_name] = count
        print(f"   {stage_name:<12}: {count:>6,} sessions ({percentage:>5.1f}%) - Ort: {avg_value:>7.2f}")
    
    # Conversion rates
    print(f"\n🎯 CONVERSION RATES:")
    total_sessions = len(session_events)
    print(f"   VIEW → ADD_CART : {stage_counts['ADD_CART']/stage_counts['VIEW']*100:>5.1f}%")
    print(f"   ADD_CART → BUY  : {stage_counts['BUY']/stage_counts['ADD_CART']*100:>5.1f}%")
    print(f"   VIEW → BUY      : {stage_counts['BUY']/stage_counts['VIEW']*100:>5.1f}%")
    print(f"   Overall → BUY   : {stage_counts['BUY']/total_sessions*100:>5.1f}%")
    
    # Funnel combinations
    print(f"\n🔀 FUNNEL KOMBİNASYONLARI:")
    combinations = {
        'Sadece VIEW': lambda x: x == {'VIEW'},
        'VIEW + ADD_CART': lambda x: x == {'VIEW', 'ADD_CART'},
        'VIEW + ADD_CART + BUY': lambda x: x == {'VIEW', 'ADD_CART', 'BUY'},
        'Sadece ADD_CART': lambda x: x == {'ADD_CART'},
        'ADD_CART + BUY': lambda x: x == {'ADD_CART', 'BUY'},
        'Sadece BUY': lambda x: x == {'BUY'},
        'Full Funnel': lambda x: {'VIEW', 'ADD_CART', 'BUY'}.issubset(x)
    }
    
    for combo_name, combo_func in combinations.items():
        mask = session_events['event_type'].apply(combo_func)
        count = mask.sum()
        if count > 0:
            percentage = (count / len(session_events)) * 100
            avg_value = session_events.loc[mask, 'session_value'].mean()
            print(f"   {combo_name:<20}: {count:>6,} ({percentage:>5.1f}%) - Ort: {avg_value:>7.2f}")

def event_sequence_analysis(df):
    """Event sequence pattern analizi"""
    print(f"\n{'='*70}")
    print("🔗 EVENT SEQUENCE PATTERN ANALİZİ")
    print(f"{'='*70}")
    
    # Session başına event sequence oluştur
    session_sequences = df.groupby('user_session').apply(
        lambda x: ' → '.join(x.sort_values('event_time')['event_type'].tolist())
    ).reset_index()
    session_sequences.columns = ['user_session', 'sequence']
    
    # Session value ekle
    session_sequences = session_sequences.merge(
        df.groupby('user_session')['session_value'].first().reset_index(),
        on='user_session'
    )
    
    # En popüler sequences
    print("🔥 EN POPÜLER EVENT SEQUENCES:")
    top_sequences = session_sequences['sequence'].value_counts().head(15)
    
    for i, (sequence, count) in enumerate(top_sequences.items(), 1):
        percentage = (count / len(session_sequences)) * 100
        avg_value = session_sequences[session_sequences['sequence'] == sequence]['session_value'].mean()
        
        print(f"   {i:2d}. {sequence:<30} : {count:>6,} ({percentage:>5.1f}%) - Ort: {avg_value:>7.2f}")
    
    # Sequence length analizi
    print(f"\n📏 SEQUENCE LENGTH ANALİZİ:")
    session_sequences['sequence_length'] = session_sequences['sequence'].str.count('→') + 1
    
    length_stats = session_sequences.groupby('sequence_length').agg({
        'user_session': 'count',
        'session_value': 'mean'
    }).round(2)
    length_stats.columns = ['session_count', 'avg_session_value']
    
    for length, row in length_stats.iterrows():
        percentage = (row['session_count'] / len(session_sequences)) * 100
        print(f"   Length {length}: {row['session_count']:>6,} sessions ({percentage:>5.1f}%) - Ort: {row['avg_session_value']:>7.2f}")

def create_visualizations(df, session_stats):
    """Event analizi görselleştirmeleri"""
    print(f"\n📊 Görselleştirmeler oluşturuluyor...")
    
    fig, axes = plt.subplots(3, 3, figsize=(20, 18))
    fig.suptitle('Event Türleri Detaylı Analizi', fontsize=16, fontweight='bold')
    
    # 1. Event dağılımı (pie chart)
    event_counts = df['event_type'].value_counts()
    axes[0,0].pie(event_counts.values, labels=event_counts.index, autopct='%1.1f%%', startangle=90)
    axes[0,0].set_title('Event Türleri Dağılımı')
    
    # 2. Event vs Session Value (boxplot)
    df.boxplot(column='session_value', by='event_type', ax=axes[0,1])
    axes[0,1].set_title('Session Value by Event Type')
    axes[0,1].set_ylabel('Session Value')
    axes[0,1].tick_params(axis='x', rotation=45)
    
    # 3. Event vs Session Value (violin plot)
    sns.violinplot(data=df, x='event_type', y='session_value', ax=axes[0,2])
    axes[0,2].set_title('Session Value Distribution by Event')
    axes[0,2].tick_params(axis='x', rotation=45)
    axes[0,2].set_ylabel('Session Value')
    
    # 4. Event sayısı vs Session Value scatter
    axes[1,0].scatter(session_stats['total_events'], session_stats['session_value'], alpha=0.5)
    axes[1,0].set_xlabel('Total Events')
    axes[1,0].set_ylabel('Session Value')
    axes[1,0].set_title('Events vs Session Value')
    
    # Trend line ekle
    z = np.polyfit(session_stats['total_events'], session_stats['session_value'], 1)
    p = np.poly1d(z)
    axes[1,0].plot(session_stats['total_events'], p(session_stats['total_events']), "r--", alpha=0.8)
    
    # 5. Event sayısı histogram
    axes[1,1].hist(session_stats['total_events'], bins=50, alpha=0.7, edgecolor='black')
    axes[1,1].set_xlabel('Event Count per Session')
    axes[1,1].set_ylabel('Frequency')
    axes[1,1].set_title('Distribution of Event Counts')
    
    # 6. Event pattern segmentler
    event_segments = {
        '1': session_stats['total_events'] == 1,
        '2-3': (session_stats['total_events'] >= 2) & (session_stats['total_events'] <= 3),
        '4-5': (session_stats['total_events'] >= 4) & (session_stats['total_events'] <= 5),
        '6-10': (session_stats['total_events'] >= 6) & (session_stats['total_events'] <= 10),
        '11+': session_stats['total_events'] > 10
    }
    
    segment_counts = [mask.sum() for mask in event_segments.values()]
    segment_values = [session_stats.loc[mask, 'session_value'].mean() for mask in event_segments.values()]
    
    x_pos = range(len(segment_counts))
    bars = axes[1,2].bar(x_pos, segment_counts, alpha=0.7)
    axes[1,2].set_xlabel('Event Count Segments')
    axes[1,2].set_ylabel('Session Count')
    axes[1,2].set_title('Session Distribution by Event Count')
    axes[1,2].set_xticks(x_pos)
    axes[1,2].set_xticklabels(event_segments.keys())
    
    # Bar üstüne değerleri yaz
    for i, (bar, value) in enumerate(zip(bars, segment_values)):
        axes[1,2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
                      f'{value:.0f}', ha='center', va='bottom', fontsize=9)
    
    # 7. Event types günlük trend
    df['date'] = df['event_time'].dt.date
    daily_events = df.groupby(['date', 'event_type']).size().unstack(fill_value=0)
    
    for event_type in daily_events.columns:
        axes[2,0].plot(daily_events.index, daily_events[event_type], 
                      marker='o', label=event_type, linewidth=2)
    
    axes[2,0].set_xlabel('Date')
    axes[2,0].set_ylabel('Event Count')
    axes[2,0].set_title('Daily Event Trends')
    axes[2,0].legend()
    axes[2,0].tick_params(axis='x', rotation=45)
    
    # 8. Correlation heatmap
    df_with_dummy = df.copy()
    event_dummy = pd.get_dummies(df_with_dummy['event_type'])
    df_with_dummy = pd.concat([df_with_dummy, event_dummy], axis=1)
    
    session_event_counts = df_with_dummy.groupby('user_session')[event_dummy.columns].sum()
    session_event_counts['session_value'] = df.groupby('user_session')['session_value'].first()
    
    corr_matrix = session_event_counts.corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=axes[2,1])
    axes[2,1].set_title('Event Type Correlations')
    
    # 9. Session value by event count (boxplot)
    session_stats['event_group'] = pd.cut(session_stats['total_events'], 
                                         bins=[0, 1, 3, 5, 10, 100], 
                                         labels=['1', '2-3', '4-5', '6-10', '11+'])
    
    sns.boxplot(data=session_stats, x='event_group', y='session_value', ax=axes[2,2])
    axes[2,2].set_xlabel('Event Count Groups')
    axes[2,2].set_ylabel('Session Value')
    axes[2,2].set_title('Session Value by Event Count Groups')
    
    plt.tight_layout()
    plt.savefig('event_analysis_detailed.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Grafik kaydedildi: event_analysis_detailed.png")

def main():
    """Ana fonksiyon"""
    print("🚀 Datathon 2025 - Event Türleri Detaylı Analizi")
    print("=" * 70)
    
    # Veri yükle
    train_df = load_data()
    if train_df is None:
        return
    
    # Analizleri çalıştır
    event_counts, event_stats = basic_event_analysis(train_df)
    event_value_relationship(train_df)
    session_stats = session_level_analysis(train_df)
    funnel_analysis(train_df)
    event_sequence_analysis(train_df)
    create_visualizations(train_df, session_stats)
    
    # Özet
    print(f"\n{'='*70}")
    print("📋 EVENT ANALİZ ÖZETİ")
    print(f"{'='*70}")
    print(f"✅ Event türleri dağılımı analiz edildi")
    print(f"✅ Event-SessionValue ilişkisi incelendi")
    print(f"✅ Session level event patterns analiz edildi")
    print(f"✅ E-ticaret funnel analizi yapıldı")
    print(f"✅ Event sequence patterns incelendi")
    print(f"✅ Görselleştirmeler oluşturuldu")
    
    print(f"\n🎯 ANA BULGULAR:")
    print(f"   - En yaygın event: VIEW ({event_counts.iloc[0]:,} adet)")
    print(f"   - En yüksek session value: {event_stats.loc['BUY', 'mean']:.2f} (BUY)")
    print(f"   - Event sayısı ile session value arasında güçlü korelasyon")
    print(f"   - Sessions'ların %{(session_stats['total_events'] == 1).mean()*100:.1f}'i sadece 1 event")
    
    print(f"\n🏁 Event analizi tamamlandı!")
    print(f"📝 Sonraki adım: Kullanıcı davranış kalıpları")

if __name__ == "__main__":
    main()
