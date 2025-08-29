#!/usr/bin/env python3
"""
Datathon 2025 - Adım 2: Veri Yükleme ve İlk Bakış
================================================

Bu script train, test ve sample submission dosyalarını yükler ve 
temel veri analizi yapar.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def load_datasets():
    """Veri setlerini yükler"""
    print("📁 Veri setleri yükleniyor...")
    
    try:
        train_df = pd.read_csv('datasets/train.csv')
        test_df = pd.read_csv('datasets/test.csv')
        sample_submission = pd.read_csv('datasets/sample_submission.csv')
        
        print("✅ Tüm veri setleri başarıyla yüklendi!")
        return train_df, test_df, sample_submission
        
    except FileNotFoundError as e:
        print(f"❌ Dosya bulunamadı: {e}")
        return None, None, None
    except Exception as e:
        print(f"❌ Veri yükleme hatası: {e}")
        return None, None, None

def basic_info(df, dataset_name):
    """Temel veri seti bilgilerini yazdırır"""
    print(f"\n{'='*60}")
    print(f"🔍 {dataset_name.upper()} VERİ SETİ ANALİZİ")
    print(f"{'='*60}")
    
    # Boyutlar
    print(f"📏 Boyutlar: {df.shape[0]:,} satır x {df.shape[1]} kolon")
    
    # Kolon isimleri ve tipleri
    print(f"\n📋 Kolonlar ve Veri Tipleri:")
    for i, (col, dtype) in enumerate(zip(df.columns, df.dtypes), 1):
        print(f"   {i:2d}. {col:<15} : {dtype}")
    
    # Memory usage
    memory_usage = df.memory_usage(deep=True).sum() / 1024**2
    print(f"\n💾 Memory kullanımı: {memory_usage:.2f} MB")
    
    # İlk birkaç satır
    print(f"\n📝 İlk 5 satır:")
    print(df.head())
    
    # Temel istatistikler (numerik kolonlar için)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        print(f"\n📊 Numerik kolonlar için temel istatistikler:")
        print(df[numeric_cols].describe())
    
    # Kategorik kolonlar için unique değer sayıları
    categorical_cols = df.select_dtypes(include=['object']).columns
    if len(categorical_cols) > 0:
        print(f"\n🏷️  Kategorik kolonlar için benzersiz değer sayıları:")
        for col in categorical_cols:
            unique_count = df[col].nunique()
            print(f"   {col:<15} : {unique_count:,} benzersiz değer")

def analyze_datetime_column(df, col_name):
    """Datetime kolonu analizi"""
    print(f"\n⏰ {col_name.upper()} ZAMAN ANALİZİ:")
    print("="*50)
    
    # Datetime'a çevir
    df[col_name] = pd.to_datetime(df[col_name])
    
    print(f"📅 Tarih aralığı:")
    print(f"   En erken: {df[col_name].min()}")
    print(f"   En geç  : {df[col_name].max()}")
    print(f"   Süre    : {(df[col_name].max() - df[col_name].min()).days} gün")
    
    # Günlük dağılım
    daily_counts = df[col_name].dt.date.value_counts().sort_index()
    print(f"\n📈 Günlük event sayıları:")
    print(f"   Ortalama: {daily_counts.mean():.0f} event/gün")
    print(f"   En az   : {daily_counts.min()} event/gün")
    print(f"   En fazla: {daily_counts.max()} event/gün")

def cross_dataset_analysis(train_df, test_df):
    """Veri setleri arası karşılaştırma"""
    print(f"\n{'='*60}")
    print("🔄 VERİ SETLERİ ARASI KARŞILAŞTIRMA")
    print(f"{'='*60}")
    
    # Ortak kolonları bul
    common_cols = set(train_df.columns) & set(test_df.columns)
    train_only = set(train_df.columns) - set(test_df.columns)
    test_only = set(test_df.columns) - set(train_df.columns)
    
    print(f"🤝 Ortak kolonlar ({len(common_cols)}): {list(common_cols)}")
    print(f"🔵 Sadece train'de ({len(train_only)}): {list(train_only)}")
    print(f"🔴 Sadece test'te ({len(test_only)}): {list(test_only)}")
    
    # Ortak kolonlar için karşılaştırma
    for col in common_cols:
        if col in train_df.columns and col in test_df.columns:
            train_unique = train_df[col].nunique()
            test_unique = test_df[col].nunique()
            
            # Ortak değerler
            if train_df[col].dtype == 'object':
                common_values = set(train_df[col].unique()) & set(test_df[col].unique())
                overlap_pct = len(common_values) / len(set(train_df[col].unique()) | set(test_df[col].unique())) * 100
                
                print(f"\n🔍 {col}:")
                print(f"   Train unique: {train_unique:,}")
                print(f"   Test unique : {test_unique:,}")
                print(f"   Overlap     : {overlap_pct:.1f}%")

def main():
    """Ana fonksiyon"""
    print("🚀 Datathon 2025 - Veri Yükleme ve İlk Bakış")
    print("=" * 60)
    
    # Veri setlerini yükle
    train_df, test_df, sample_submission = load_datasets()
    
    if train_df is None:
        return
    
    # Her veri seti için temel analiz
    basic_info(train_df, "TRAIN")
    basic_info(test_df, "TEST") 
    basic_info(sample_submission, "SAMPLE SUBMISSION")
    
    # Datetime analizi
    if 'event_time' in train_df.columns:
        analyze_datetime_column(train_df, 'event_time')
    
    # Veri setleri arası karşılaştırma
    cross_dataset_analysis(train_df, test_df)
    
    # Özet
    print(f"\n{'='*60}")
    print("📋 ÖZET BİLGİLER")
    print(f"{'='*60}")
    print(f"🔢 Train satır sayısı    : {len(train_df):,}")
    print(f"🔢 Test satır sayısı     : {len(test_df):,}")
    print(f"🔢 Submission satır sayısı: {len(sample_submission):,}")
    print(f"🎯 Hedef değişken        : session_value")
    print(f"🆔 Tahmin edilecek       : {test_df['user_session'].nunique():,} unique session")
    
    print(f"\n🏁 Veri yükleme ve ilk bakış tamamlandı!")
    print(f"📝 Sonraki adım: Veri kalitesi kontrolü")

if __name__ == "__main__":
    main()
